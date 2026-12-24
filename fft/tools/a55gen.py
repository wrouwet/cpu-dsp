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
MULC = {'fmul', 'fmla', 'fmls', 'sqrdmulh', 'sqrdmlah', 'sqrdmlsh', 'mul', 'mla', 'mls'}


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
        s.ops.append(Op(fmt, [d], srcs, cls, 4, tied=tied))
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

    def stp(s, a, b, ptr, off):
        s.ops.append(Op('stp\tq{s0n}, q{s1n}, [%s, #{off}]' % ptr, [], [a, b], 'st', 1, st=1,
                        ptr=ptr, off=off))

    def stn(s, n, vs, ptr, arr='4s', half=False):
        s.tuples.append(list(vs))
        regs = ', '.join('{s%d}.%s' % (k, arr) for k in range(n))
        s.ops.append(Op('st%d\t{{%s}}, [%s]' % (n, regs, ptr), [], vs, 'st', 1, st=n * (1 if half else 2),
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


def modulo_schedule(k, ii_min=None, max_ii=400):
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
    for i, o in enumerate(ops):
        if isinstance(o.ptr, str) and o.regoff and o.ptr in bump_of:
            edges.append((i, bump_of[o.ptr], 0, 0))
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
    order = sorted(range(n), key=lambda i: -h[i])
    while ii <= max_ii:
        sched = _try(ops, order, pred, succ, ii)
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


def _slot_ok(mrt, ii, t, o):
    """At most two ops per cycle and at most one add-class ASIMD op; the
    emitted order within a cycle is add-class, multiply-class, the rest.
    Register writes retire in program order: an op issued d cycles after
    an earlier one must have latency >= the earlier latency - d."""
    c = mrt[t % ii]
    if len(c['ops']) >= 2:
        return False
    if o.cls == 'add' and any(x.cls == 'add' for x in c['ops']):
        return False
    if o.cls == 'mul':
        # two multiply units, each held two cycles by a q-form op
        prev = sum(1 for x in mrt[(t - 1) % ii]['ops'] if x.cls == 'mul')
        cur = sum(1 for x in c['ops'] if x.cls == 'mul')
        nxt = sum(1 for x in mrt[(t + 1) % ii]['ops'] if x.cls == 'mul')
        if prev + cur + 1 > 2 or cur + 1 + nxt > 2:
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
    if lo is not None:
        ro = RANK.get(o.cls, 2)
        for d in range(0, min(8, ii)):
            for x in mrt[(t - d) % ii]['ops']:
                lx = _wlat(x)
                if lx is None:
                    continue
                if d == 0:
                    if RANK.get(x.cls, 2) <= ro:      # x before o in the cycle
                        if lo < lx:
                            return False
                    elif lx < lo:                    # o before x
                        return False
                elif lo < lx - d:
                    return False
            if d:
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
    fp_first = [i for i in order if ops[i].cls in ('add', 'mul')] + \
               [i for i in order if ops[i].cls not in ('add', 'mul')]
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
    # sink ops without data predecessors (loads, bumps) towards their
    # consumers to keep lifetimes short
    for i in sorted(range(n), key=lambda i: -t[i]):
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
    return t


def _unplace(mrt, ii, t, o):  # noqa
    c = mrt[t % ii]
    c['ops'].remove(o)
    for d in range(o.ld):
        mrt[(t + d) % ii]['ld'] = False
    for d in range(o.st):
        mrt[(t + d) % ii]['st'] = False


# ---------------------------------------------------------------- registers

class Alloc:
    def __init__(s, k):
        s.k = k


def allocate(k, vpool):
    """Modulo register allocation: each SSA value lives from its producer's
    issue to its last reader's issue (absolute schedule times); the next
    iteration's instance is written II cycles later, so lifetimes must not
    exceed II. Tied values (accumulates) share registers; tuples take
    consecutive registers."""
    ops, ii = k.ops, k.ii
    # union-find for tied values
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for o in ops:
        if o.tied:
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
    for r in set(prod_t) | set(use_t):
        if r in k.fixed:
            continue
        a = prod_t.get(r)
        b = use_t.get(r, a)
        if a is None:
            raise RuntimeError('value %s read but never written' % r)
        if b - a >= ii:
            raise RuntimeError('lifetime of %s (%d..%d) exceeds II %d' % (r, a, b, ii))
        vals[r] = (a, b)
    # tuples: group intervals
    tup_of = {}
    for tp in k.tuples:
        roots = [find(v) for v in tp]
        for j, r in enumerate(roots):
            tup_of[r] = (tuple(roots), j)
    units = []
    seen = set()
    for r, (a, b) in vals.items():
        if r in seen:
            continue
        if r in tup_of:
            roots = tup_of[r][0]
            iv = [vals[x] for x in roots]
            units.append((list(roots), [(x[0], x[1]) for x in iv]))
            seen.update(roots)
        else:
            units.append(([r], [(a, b)]))
            seen.add(r)

    def busy(intervals, reg_iv, reg):
        for (a, b) in intervals:
            for (c, d) in reg_iv.get(reg, []):
                # modulo overlap of [a, b] and [c, d] (closed, mod ii)
                for sh in (-ii, 0, ii):
                    if a <= d + sh and c + sh <= b:
                        return True
        return False

    reg_iv = {}
    assign = {}
    pool = [int(r[1:]) for r in vpool]
    # longest-first, tuples first
    units.sort(key=lambda u: (-len(u[0]), -(max(b for a, b in u[1]) - min(a for a, b in u[1]))))
    for roots, ivs in units:
        n = len(roots)
        ok = False
        for base in pool:
            regs = [base + j for j in range(n)]
            if any(r not in pool for r in regs):
                continue
            if any(busy([ivs[j]], reg_iv, regs[j]) for j in range(n)):
                continue
            for j in range(n):
                reg_iv.setdefault(regs[j], []).append(ivs[j])
                assign[roots[j]] = 'v%d' % regs[j]
            ok = True
            break
        if not ok:
            raise RuntimeError('out of vector registers')
    for v, r in k.fixed.items():
        assign[v] = r
    k.reg = lambda v: assign[find(v)]
    k.used_v = sorted({int(r[1:]) for r in assign.values()})


# ---------------------------------------------------------------- emit

def _fmt(k, o, bumped):
    d = {}
    for j, v in enumerate(o.dst):
        r = k.reg(v)
        d['d%d' % j] = r
        d['d%dn' % j] = r[1:]
    for j, v in enumerate(o.src):
        r = k.reg(v)
        d['s%d' % j] = r
        d['s%dn' % j] = r[1:]
    if isinstance(o.ptr, str) and not o.regoff:
        off = o.off - (k.bumps.get(o.ptr, 0) if bumped.get(o.ptr) else 0)
        d['off'] = off
        line = o.fmt.format(**d)
        if off < 0 or (off % 16 and 'q' in line.split()[1][:2]):
            line = line.replace('ldr\t', 'ldur\t').replace('str\t', 'stur\t')
            if line.startswith('stp') or line.startswith('ldp'):
                pass
        return '\t' + line
    return '\t' + o.fmt.format(**d)


def body_order(k):
    """Ops sorted by issue slot within the II (steady state)."""
    ops = k.ops
    key = []
    for idx, o in enumerate(ops):
        slot = o.t % k.ii
        rank = {'add': 0, 'mul': 1}.get(o.cls, 2)
        key.append((slot, rank, idx))
    return [ops[i] for _, _, i in sorted(key)]


def emit(k, prologue_lines=(), epilogue_lines=(), loop_label=None):
    """Steady-state loop with prologue/epilogue copies for the pipeline.
    Returns assembly lines. The loop runs count - (nstage-1) times; the
    caller guarantees count >= nstage."""
    order = body_order(k)
    S = k.nstage
    L = loop_label or '.L%s_loop' % k.name
    out = []

    def stage(o):
        return o.t // k.ii

    def part(sel):
        bumped = {}
        lines = []
        for o in order:
            if isinstance(o.ptr, tuple):
                if o.ptr[0] == 'bump':
                    if sel(stage_of_ptr(o.ptr[1])):
                        lines.append('\t' + o.fmt)
                        bumped[o.ptr[1]] = True
                continue
            if sel(stage(o)):
                lines.append(_fmt(k, o, bumped))
        return lines

    # a pointer bump belongs to the stage of the memory ops using it
    pst = {}
    for o in k.ops:
        if isinstance(o.ptr, str):
            pst.setdefault(o.ptr, set()).add(stage(o))
    for p, ss in pst.items():
        if len(ss) != 1:
            raise RuntimeError('pointer %s used in stages %s' % (p, ss))

    def stage_of_ptr(p):
        return next(iter(pst[p]))

    out += list(prologue_lines)
    # prologue: step i runs stages 0..i
    for i in range(S - 1):
        out += part(lambda s, i=i: s <= i)
    out.append('\tsubs\t%s, %s, #%d' % (k.count, k.count, S - 1))
    out.append('\tb.eq\t%s_epi' % L)
    out.append('\t.p2align 4')
    out.append('%s:' % L)
    out += _loop_body(k, order)
    out.append('\tb.ne\t%s' % L)
    out.append('%s_epi:' % L)
    # epilogue: step i runs stages i+1..S-1
    for i in range(S - 1):
        out += part(lambda s, i=i: s > i)
    out += list(epilogue_lines)
    return out


def _loop_body(k, order):
    """Steady-state body; the counter decrement goes after the cycle-0 ops."""
    bumped, out, subs = {}, [], False
    for o in order:
        if not subs and o.t % k.ii > 0:
            out.append('\tsubs\t%s, %s, #1' % (k.count, k.count))
            subs = True
        if isinstance(o.ptr, tuple):
            out.append('\t' + o.fmt)
            if o.ptr[0] == 'bump':
                bumped[o.ptr[1]] = True
            continue
        out.append(_fmt(k, o, bumped))
    if not subs:
        out.append('\tsubs\t%s, %s, #1' % (k.count, k.count))
    return out


def steady_lines(k):
    return _loop_body(k, body_order(k)) + ['\tb.ne\t.Lx']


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
