"""Software-pipelined AArch64 loop generator for the Cortex-A55 (FFT kernels).

A kernel is the DAG of one loop iteration (one group of points) over SSA
values. The generator modulo-schedules it against a model of llvm-mca's
Cortex-A55 rules, allocates registers over the modulo lifetimes (register
tuples for LD2/ST2/ST4), and emits prologue, steady-state loop and
epilogue. tools/gen_fft_a55.py describes the kernels; llvm-mca checks the
result (check_loop).

Model (llvm-mca -mcpu=cortex-a55, probed with timelines):
  - two instructions per cycle, in order;
  - a q-form FP/ASIMD op must lead its cycle; the second slot may hold a
    multiply-class op (FMUL by element, FMLA/FMLS) after an FP op, or a
    non-ASIMD op; two add-class ops never pair;
  - one load and one store per cycle; LD2 holds the load pipe 4 cycles,
    ST2/ST4 the store pipe 4 cycles; STP q one cycle;
  - latencies: FP 4, LDR q 3 (4 with a register offset), LD2 7, ALU 1.
Post-indexed addressing is avoided (it stalls behind long-latency ops);
pointer bumps are separate ALU ops and the immediate offsets of memory ops
around them are adjusted.
"""
import os
import re
import subprocess
import tempfile

ADDC = {'fadd', 'fsub', 'fneg', 'add', 'sub', 'shadd', 'shsub', 'sqadd', 'sqsub', 'zip1', 'zip2',
        'trn1', 'trn2', 'uzp1', 'uzp2', 'ext', 'mov', 'sxtl', 'scvtf', 'fcvtns', 'sqxtn', 'srhadd',
        'neg', 'sqneg', 'rev64', 'sshr', 'srshr', 'sqrshrn', 'sshll', 'xtn'}
# Only float multiplies use the A55 model's multiply units; integer ASIMD
# ops (SQRDMULH too) are add-class.
MULC = {'fmul', 'fmla', 'fmls'}
VLAT = {'shadd': 2, 'shsub': 2, 'srhadd': 2, 'sqadd': 3, 'sqsub': 3}


class Op:
    def __init__(s, fmt, dst, src, cls, lat, ld=0, st=0, tied=False, ptr=None, off=0, regoff=False):
        s.fmt, s.dst, s.src, s.cls, s.lat = fmt, list(dst), list(src), cls, lat
        s.ld, s.st = ld, st            # cycles the load/store pipe is held
        s.tied = tied                  # dst[0] shares src[0]'s register (accumulate)
        s.ptr, s.off, s.regoff = ptr, off, regoff
        s.t = None


class Kernel:
    """One iteration. GPR names are physical (x0..x28, w..); vector values
    are SSA names; `fixed` vector values live in given registers for the
    whole kernel (twiddles, constants)."""

    def __init__(s, name):
        s.name = name
        s.ops = []
        s.tuples = []        # lists of values that need consecutive registers
        s.fixed = {}         # value -> 'vN'
        s.bumps = {}         # ptr -> bytes per iteration
        s.count = None       # GPR holding the iteration count

    # vector ops
    def v(s, mn, d, *srcs, arr='4s', tied=False, lane=None):
        cls = 'mul' if mn in MULC else 'add'
        if lane is not None:
            fmt = '%s\t{d0}.%s, {s%d}.%s, {s%d}.%s[%d]' % (
                mn, arr, 1 if tied else 0, arr, 2 if tied else 1, arr[-1], lane)
        else:
            parts = ['{s%d}.%s' % (k, arr) for k in range(1 if tied else 0, len(srcs))]
            fmt = mn + '\t{d0}.' + arr + ', ' + ', '.join(parts)
        s.ops.append(Op(fmt, [d], srcs, cls, VLAT.get(mn, 4), tied=tied))
        return d

    def raw(s, fmt, dst, src, cls, lat=4):
        s.ops.append(Op(fmt, dst, src, cls, lat))

    def ldq(s, d, ptr, off, regoff=None):
        if regoff:
            s.ops.append(Op('ldr\tq{d0n}, [%s, %s]' % (ptr, regoff), [d], [], 'ld', 4, ld=1, ptr=ptr,
                            regoff=True))
        else:
            s.ops.append(Op('ldr\tq{d0n}, [%s, #{off}]' % ptr, [d], [], 'ld', 3, ld=1, ptr=ptr, off=off))

    def ldd(s, d, ptr, off):
        s.ops.append(Op('ldr\td{d0n}, [%s, #{off}]' % ptr, [d], [], 'ld', 3, ld=1, ptr=ptr, off=off))

    def ld2(s, ds, ptr, arr='4s'):
        s.tuples.append(list(ds))
        s.ops.append(Op('ld2\t{{{d0}.%s, {d1}.%s}}, [%s]' % (arr, arr, ptr), ds, [], 'ld', 7, ld=4,
                        ptr=ptr, regoff=True))

    def stq(s, v, ptr, off):
        s.ops.append(Op('str\tq{s0n}, [%s, #{off}]' % ptr, [], [v], 'st', 1, st=1, ptr=ptr, off=off))

    def stq_reg(s, v, ptr, regoff):
        s.ops.append(Op('str\tq{s0n}, [%s, %s]' % (ptr, regoff), [], [v], 'st', 1, st=1, ptr=ptr,
                        regoff=True))

    def stp(s, a, b, ptr, off):
        s.ops.append(Op('stp\tq{s0n}, q{s1n}, [%s, #{off}]' % ptr, [], [a, b], 'st', 1, st=1,
                        ptr=ptr, off=off))

    def stn(s, n, vs, ptr, arr='4s', half=False):
        s.tuples.append(list(vs))
        regs = ', '.join('{s%d}.%s' % (k, arr) for k in range(n))
        s.ops.append(Op('st%d\t{{%s}}, [%s]' % (n, regs, ptr), [], vs, 'st', 1, st=4,
                        ptr=ptr, regoff=True))

    def bump(s, ptr, inc):
        s.bumps[ptr] = inc


# ---------------------------------------------------------------- schedule

def _deps(k):
    """(pred, succ, latency, distance) edges over k.ops incl. pointer bumps."""
    ops = k.ops
    prod = {}
    for i, o in enumerate(ops):
        for d in o.dst:
            prod[d] = i
    edges = []
    for i, o in enumerate(ops):
        for v in o.src:
            if v in prod:
                edges.append((prod[v], i, ops[prod[v]].lat, 0))
    return edges


def modulo_schedule(k, ii_min=None, max_ii=400, attempts=60, seed=12345):
    ops = k.ops
    n = len(ops)
    # pointer bump ops and loop control are added here
    for p, inc in k.bumps.items():
        ops.append(Op('add\t%s, %s, #%d' % (p, p, inc) if inc >= 0 else 'sub\t%s, %s, #%d' % (p, p, -inc),
                      [], [], 'alu', 1, ptr=('bump', p)))
    n = len(ops)
    edges = _deps(k)
    # a register-offset memory op must precede the bump of its pointer
    # (same iteration); an immediate-offset one may go anywhere.
    bump_of = {o.ptr[1]: i for i, o in enumerate(ops) if isinstance(o.ptr, tuple) and o.ptr[0] == 'bump'}
    k.bump_of = bump_of
    # resource lower bound
    issue = n + 1
    nld = sum(o.ld for o in ops)
    nst = sum(o.st for o in ops)
    nadd = sum(1 for o in ops if o.cls == 'add')
    nfp = sum(1 for o in ops if o.cls in ('add', 'mul'))
    res = max((issue + 1) // 2, nld, nst, nadd, (nfp + 1) // 2)
    ii = max(res, ii_min or 0)
    succ = [[] for _ in range(n)]
    pred = [[] for _ in range(n)]
    for a, b, lat, dist in edges:
        succ[a].append((b, lat, dist))
        pred[b].append((a, lat, dist))
    # height-based priority
    h = [0] * n
    for _ in range(n):
        ch = False
        for a in range(n):
            v = max([h[b] + lat for b, lat, dist in succ[a] if dist == 0] + [ops[a].lat])
            if v > h[a]:
                h[a], ch = v, True
        if not ch:
            break
    import random
    rng = random.Random(seed)
    while ii <= max_ii:
        sched = None
        for attempt in range(attempts):
            noise = 0 if attempt == 0 else 3
            order = sorted(range(n), key=lambda i: -(h[i] + rng.random() * noise))
            sched = _try(ops, order, pred, succ, ii)
            if sched is not None:
                for i, t in enumerate(sched):
                    ops[i].t = t
                k.ii = ii
                if _sides_ok(k):
                    break
                sched = None
        if sched is not None:
            for i, t in enumerate(sched):
                ops[i].t = t
            k.ii = ii
            k.nstage = max(sched) // ii + 1
            return ii
        ii += 1
    raise RuntimeError('no schedule')


RANK = {'add': 0, 'mul': 1}


def _wlat(o):
    """Latency that counts for in-order write-back, or None (no register write)."""
    if o.cls == 'st':
        return None
    if o.cls == 'br':
        return 1
    if o.cls == 'alu':
        return 3
    return o.lat


def _okey(k, o):
    """emission key: slot, then write-back latency (stores first, branch last)"""
    wl = _wlat(o)
    wl = -1 if wl is None else wl
    if o.cls == 'add':
        wl = -2
    if o.cls == 'br':
        wl = 99
    return (o.t % k.ii, wl, k.ops.index(o))


def _before(k, a, b):
    return _okey(k, a) < _okey(k, b)


def _sides_ok(k):
    """The pointer of a memory op in stage s at a point after/before its
    bump in step g holds base + inc*(g + bumped); the op addresses
    iteration g - s, so its offset is off - inc*(s + bumped). Offset-less
    ops (register offset, LD2/ST2/ST4) need that to be 0: they must agree
    on one pre-bias of the pointer."""
    k.bias = {}
    for p, bi in k.bump_of.items():
        b = k.ops[bi]
        inc = k.bumps[p]
        need = {inc * (o.t // k.ii + (1 if _before(k, b, o) else 0))
                for o in k.ops if o.ptr == p and o.regoff}
        if len(need) > 1:
            return False
        if need:
            k.bias[p] = -need.pop()
    return True


RANK = {'add': 0, 'mul': 1}


def _wlat(o):
    """Latency that counts for in-order write-back, or None (no register write)."""
    if o.cls == 'st':
        return None
    if o.cls == 'br':
        return 1
    if o.cls == 'alu':
        return 3
    return o.lat


def _okey(k, o):
    """emission key: slot, then write-back latency (stores first, branch last)"""
    wl = _wlat(o)
    wl = -1 if wl is None else wl
    if o.cls == 'add':
        wl = -2
    if o.cls == 'br':
        wl = 99
    return (o.t % k.ii, wl, k.ops.index(o))


def _macu(o):
    """multiply units held (each for two cycles)"""
    if o.cls != 'mul':
        return 0
    return 2 if o.fmt.startswith('fmul') and '[' not in o.fmt else 1


def _slot_ok(mrt, ii, t, o):
    """At most two ops per cycle, never two add-class ASIMD ops; two
    multiply units, each held two cycles (a vector-by-vector FMUL takes
    both). Within a cycle the ops are emitted in order of write-back
    latency, so the in-order write-back rule only binds across cycles: an
    op issued d cycles after another must have latency >= theirs - d. The
    loop branch (latency 1) shares its cycle only with stores."""
    c = mrt[t % ii]
    if len(c['ops']) >= 2:
        return False
    if o.cls == 'add' and any(x.cls == 'add' for x in c['ops']):
        return False
    mu = _macu(o)
    if mu:
        prev = sum(_macu(x) for x in mrt[(t - 1) % ii]['ops'])
        cur = sum(_macu(x) for x in c['ops'])
        nxt = sum(_macu(x) for x in mrt[(t + 1) % ii]['ops'])
        if prev + cur + mu > 2 or cur + mu + nxt > 2:
            return False
    if o.ld:
        for d in range(o.ld):
            if mrt[(t + d) % ii]['ld']:
                return False
    if o.st:
        for d in range(o.st):
            if mrt[(t + d) % ii]['st']:
                return False
    lo = _wlat(o)
    for x in c['ops']:
        if (x.cls == 'br' and lo is not None) or (o.cls == 'br' and _wlat(x) is not None):
            return False
        # an add-class op leads its cycle; what follows must not write back earlier
        a, b = (o, x) if o.cls == 'add' else (x, o) if x.cls == 'add' else (None, None)
        if a is not None and _wlat(b) is not None and _wlat(b) < _wlat(a):
            return False
    if lo is not None:
        for d in range(1, min(8, ii)):
            for x in mrt[(t - d) % ii]['ops']:
                lx = _wlat(x)
                if lx is not None and lo < lx - d:
                    return False
            for x in mrt[(t + d) % ii]['ops']:
                lx = _wlat(x)
                if lx is not None and lx < lo - d:
                    return False
    return True


def _place(mrt, ii, t, o):
    c = mrt[t % ii]
    c['ops'].append(o)
    for d in range(o.ld):
        mrt[(t + d) % ii]['ld'] = True
    for d in range(o.st):
        mrt[(t + d) % ii]['st'] = True


CTL_SUBS = Op('subs', [], [], 'alu', 3)
CTL_BR = Op('b', [], [], 'br', 1)        # retires in order with latency 1


def _try(ops, order, pred, succ, ii):
    n = len(ops)
    mrt = [{'ops': [], 'ld': False, 'st': False} for _ in range(ii)]
    mrt[0]['ops'].append(CTL_SUBS)
    mrt[ii - 1]['ops'].append(CTL_BR)
    t = [None] * n
    # FP ops cannot follow a non-FP op in the same cycle: a non-FP op
    # placed first in a cycle blocks FP ops there. Keep it simple: FP ops
    # are placed first (they are the critical resource), then the rest.
    isbump = [isinstance(o.ptr, tuple) and o.ptr[0] == 'bump' for o in ops]
    fp_first = [i for i in order if not isbump[i]]
    # ASAP times from data deps (dist 0), resolved in topological order
    done = set()
    pending = list(fp_first)
    guard = 0
    while pending:
        guard += 1
        if guard > 20 * n * n:
            return None
        i = None
        for j in pending:
            if all(a in done for a, lat, dist in pred[j] if dist == 0):
                i = j
                break
        if i is None:
            return None
        pending.remove(i)
        e = max([t[a] + lat for a, lat, dist in pred[i] if dist == 0] + [0])
        for tt in range(e, e + ii):
            if _slot_ok(mrt, ii, tt, ops[i]):
                _place(mrt, ii, tt, ops[i])
                t[i] = tt
                break
        else:
            return None
        done.add(i)
    # sink ops without data predecessors (loads) towards their consumers
    # to keep lifetimes short
    for i in sorted((i for i in range(n) if not isbump[i]), key=lambda i: -t[i]):
        if any(dist == 0 for a, lat, dist in pred[i]):
            continue
        cons = [t[b] - lat for b, lat, dist in succ[i] if dist == 0]
        if not cons:
            continue
        hi = min(cons)
        if hi <= t[i]:
            continue
        _unplace(mrt, ii, t[i], ops[i])
        for tt in range(hi, t[i] - 1, -1):
            if _slot_ok(mrt, ii, tt, ops[i]):
                _place(mrt, ii, tt, ops[i])
                t[i] = tt
                break
    # pointer bumps: a slot before or after all offset-less ops of the pointer
    for i in range(n):
        if not isbump[i]:
            continue
        p = ops[i].ptr[1]
        keys = [(t[j] % ii, -1 if _wlat(ops[j]) is None else _wlat(ops[j])) for j in range(n)
                if not isbump[j] and ops[j].ptr == p and ops[j].regoff]
        lo = min(keys) if keys else None
        hi = max(keys) if keys else None
        for tt in range(ii):
            key = (tt, 3)
            if keys and not (key < lo or key > hi):
                continue
            if _slot_ok(mrt, ii, tt, ops[i]):
                _place(mrt, ii, tt, ops[i])
                t[i] = tt
                break
        else:
            return None
    return t


def _unplace(mrt, ii, t, o):  # noqa
    c = mrt[t % ii]
    c['ops'].remove(o)
    for d in range(o.ld):
        mrt[(t + d) % ii]['ld'] = False
    for d in range(o.st):
        mrt[(t + d) % ii]['st'] = False


# ---------------------------------------------------------------- registers

def allocate(k, vpool, max_unroll=3):
    """Modulo register allocation with modulo variable expansion: each SSA
    value lives from its producer's issue to its last reader's issue
    (absolute schedule times). Lifetimes longer than II need several
    registers, so the steady-state loop is emitted U times (U = the
    longest lifetime in IIs, rounded up) and instance j of a value (the
    iterations = j mod U) gets its own register. Tied values (accumulates)
    share registers; tuples take consecutive registers."""
    ops, ii = k.ops, k.ii
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    readers = {}
    for o in ops:
        for v in o.src:
            readers[v] = readers.get(v, 0) + 1
    for o in ops:
        if o.tied:
            if readers.get(o.src[0], 0) != 1:
                raise ValueError('tied accumulator %s has other readers' % o.src[0])
            parent[find(o.dst[0])] = find(o.src[0])
    prod_t, use_t = {}, {}
    for o in ops:
        for d in o.dst:
            r = find(d)
            prod_t[r] = min(prod_t.get(r, 1 << 30), o.t)
        for v in o.src:
            r = find(v)
            use_t[r] = max(use_t.get(r, -1), o.t)
    vals = {}
    U = 1
    for r in set(prod_t) | set(use_t):
        if r in k.fixed:
            continue
        a_ = prod_t.get(r)
        if a_ is None:
            raise RuntimeError('value %s read but never written' % r)
        b_ = use_t.get(r, a_)
        vals[r] = (a_, b_)
        U = max(U, (b_ - a_) // ii + 1)
    if U > max_unroll:
        raise RuntimeError('unroll %d needed' % U)
    P = U * ii
    tup_of = {}
    for tp in k.tuples:
        roots = [find(v) for v in tp]
        for j, r in enumerate(roots):
            tup_of[r] = tuple(roots)
    units, seen = [], set()
    for r in vals:
        if r in seen:
            continue
        roots = list(tup_of.get(r, (r,)))
        seen.update(roots)
        for j in range(U):
            units.append(([(x, j) for x in roots],
                          [(vals[x][0] + j * ii, vals[x][1] + j * ii) for x in roots]))

    def overlap(iv, lst):
        a_, b_ = iv
        for (c, d) in lst:
            for sh in (-P, 0, P):
                if a_ <= d + sh and c + sh <= b_:
                    return True
        return False

    reg_iv, assign = {}, {}
    pool = [int(r[1:]) for r in vpool]
    units.sort(key=lambda u: (-len(u[0]), -max(b_ - a_ for a_, b_ in u[1])))
    for keys, ivs in units:
        n = len(keys)
        for base in pool:
            regs = [base + j for j in range(n)]
            if any(r not in pool for r in regs):
                continue
            if any(overlap(ivs[j], reg_iv.get(regs[j], [])) for j in range(n)):
                continue
            for j in range(n):
                reg_iv.setdefault(regs[j], []).append(ivs[j])
                assign[keys[j]] = 'v%d' % regs[j]
            break
        else:
            raise RuntimeError('out of vector registers')
    k.U = U

    def reg(v, inst):
        if v in k.fixed:
            return k.fixed[v]
        return assign[(find(v), inst % U)]
    k.regi = reg
    k.used_v = sorted({int(r[1:]) for r in list(assign.values()) + list(k.fixed.values())})


# ---------------------------------------------------------------- emit

def _fmt(k, o, bumped, copy):
    inst = copy - o.t // k.ii
    d = {}
    for j, v in enumerate(o.dst):
        r = k.regi(v, inst)
        d['d%d' % j] = r
        d['d%dn' % j] = r[1:]
    for j, v in enumerate(o.src):
        r = k.regi(v, inst)
        d['s%d' % j] = r
        d['s%dn' % j] = r[1:]
    if isinstance(o.ptr, str) and not o.regoff:
        inc = k.bumps.get(o.ptr, 0)
        off = o.off - k.bias.get(o.ptr, 0) - inc * (o.t // k.ii + (1 if bumped.get(o.ptr) else 0))
        d['off'] = off
        line = o.fmt.format(**d)
        if off < 0 or (off % 16 and line.split()[1].startswith('q')):
            line = line.replace('ldr\t', 'ldur\t').replace('str\t', 'stur\t')
        return '\t' + line
    return '\t' + o.fmt.format(**d)


def body_order(k):
    """Ops in emission order (steady state)."""
    for o in k.ops:
        pass
    return sorted(k.ops, key=lambda o: _okey(k, o))


def _pointer_stages(k):
    pst = {}
    for o in k.ops:
        if isinstance(o.ptr, str):
            pst.setdefault(o.ptr, set()).add(o.t // k.ii)
    for p, ss in pst.items():
        if len(ss) != 1:
            raise RuntimeError('pointer %s used in stages %s' % (p, ss))
    return {p: next(iter(ss)) for p, ss in pst.items()}


def _part(k, order, copy, sel, ctl=None):
    """One copy of the body, ops whose stage passes sel. ctl: counter
    decrement to place after the cycle-0 ops (steady state only)."""
    bumped, lines, done = {}, [], ctl is None
    for o in order:
        if not done and _okey(k, o)[:2] > (0, 3):
            lines.append(ctl)
            done = True
        if isinstance(o.ptr, tuple):
            if o.ptr[0] == 'bump':
                lines.append('\t' + o.fmt)
                bumped[o.ptr[1]] = True
            continue
        if sel(o.t // k.ii):
            lines.append(_fmt(k, o, bumped, copy))
    if not done:
        lines.append(ctl)
    return lines


def emit(k, prologue_lines=(), epilogue_lines=(), loop_label=None):
    """Prologue, steady-state loop (U copies) and epilogue. The pipeline
    covers count >= nstage - 1 iterations; the loop body count R =
    count - (nstage - 1) need not be a multiple of U."""
    order = body_order(k)
    S, U = k.nstage, k.U
    L = loop_label or '.L%s_loop' % k.name
    c = k.count
    out = list(prologue_lines)
    for p, b in sorted(k.bias.items()):
        out.append('\tsub\t%s, %s, #%d' % (p, p, -b) if b < 0 else '\tadd\t%s, %s, #%d' % (p, p, b))
    for g in range(S - 1):                       # prologue: step g runs stages 0..g
        out += _part(k, order, g, lambda s, g=g: s <= g)
    g0 = S - 1                                   # global step of the first loop body

    def epilogue(g):
        lines = []
        for i in range(S - 1):                   # step i runs stages i+1..S-1
            lines += _part(k, order, g + i, lambda s, i=i: s > i)
        return lines + list(epilogue_lines)

    if U == 1:
        out += ['\tsubs\t%s, %s, #%d' % (c, c, S - 1), '\tb.eq\t%s_epi' % L, '\t.p2align 4', L + ':']
        out += _part(k, order, g0, lambda s: True, '\tsubs\t%s, %s, #1' % (c, c))
        out += ['\tb.ne\t' + L, L + '_epi:']
        out += epilogue(g0)
        return out
    # U copies per loop iteration; counter biased so that it ends at
    # (R mod U) - U
    out += ['\tsubs\t%s, %s, #%d' % (c, c, S - 1 + U), '\tb.lt\t%s_rem' % L, '\t.p2align 4', L + ':']
    for u in range(U):
        out += _part(k, order, g0 + u, lambda s: True,
                     '\tsubs\t%s, %s, #%d' % (c, c, U) if u == U - 1 else None)
    out += ['\tb.ge\t' + L, L + '_rem:', '\tadd\t%s, %s, #%d' % (c, c, U)]
    # c = R mod U: run that many more bodies, then the matching epilogue
    for r in range(U):
        out += ['%s_r%d:' % (L, r)]
        if r < U - 1:
            out += ['\tcmp\t%s, #%d' % (c, r), '\tb.ne\t%s_r%d' % (L, r + 1)]
        for u in range(r):
            out += _part(k, order, g0 + u, lambda s: True)
        out += epilogue(g0 + r)
    return out


def steady_lines(k):
    order = body_order(k)
    lines = []
    for u in range(k.U):
        lines += _part(k, order, u, lambda s: True,
                       '\tsubs\t%s, %s, #1' % (k.count, k.count) if u == k.U - 1 else None)
    return lines + ['\tb.ne\t.Lx']


def mca_cycles(lines, cpu='cortex-a55', iters=100):
    """llvm-mca cycles per iteration of a loop body."""
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False,
                                     dir=os.environ.get('MCA_TMP')) as f:
        f.write('.Lx:\n' + '\n'.join(lines) + '\n')
        src = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=%d' % iters,
                            '-mattr=+rdm', src], capture_output=True, text=True)
    finally:
        os.unlink(src)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        raise RuntimeError(r.stderr[:3000])
    return int(m.group(1)) / iters
