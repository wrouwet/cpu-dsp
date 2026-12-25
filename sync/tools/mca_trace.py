#!/usr/bin/env python3
"""End-to-end cycle estimates with llvm-mca from an executed-block profile.

Runs a static AArch64 binary under qemu-aarch64 with exec logging streamed
through a pipe (nothing is written to disk), counts how often each
translation block (basic block) runs between the first two calls of
`sync_mark`, and charges each block its llvm-mca steady-state cycles
(the block repeated 100 times) times its count, for -mcpu=cortex-a55,
-mcpu=cortex-a78 and -mcpu=neoverse-n1 (LLVM 21's cortex-a78 uses an older
big-core model; Neoverse N1, an A76 derivative, is the A78-class
cross-check). Hot loops are single blocks, so their cost is exactly
llvm-mca's loop throughput; cold code is estimated in isolation (no
inter-block overlap, which makes the estimate slightly pessimistic for the
out-of-order A78). Caches and branch prediction are not modelled.

  tools/mca_trace.py [--top N] binary args...
"""
import collections
import re
import subprocess
import sys

BR = re.compile(r'^(b|bl|br|blr|ret|cbz|cbnz|tbz|tbnz|b\..*)$')


def disasm(binary):
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, owner, order, marker, cur = {}, {}, [], None, None
    for line in dis.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', line)
        if m:
            cur = m.group(2)
            if cur == 'sync_mark':
                marker = int(m.group(1), 16)
            continue
        m = re.match(r'^\s+([0-9a-f]+):\t(\S+)\s*(.*)$', line)
        if not m:
            continue
        pc, mn, ops = int(m.group(1), 16), m.group(2), m.group(3)
        ops = re.sub(r'\s*//.*$', '', ops)
        ops = re.sub(r'\s*<[^>]*>', '', ops)
        if mn in ('b', 'bl', 'adr', 'adrp') or mn.startswith('b.'):
            ops = re.sub(r'(^|, )[0-9a-f]+$', r'\1.Lt', ops)
        elif mn in ('cbz', 'cbnz', 'tbz', 'tbnz'):
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)
        elif mn.startswith('ldr') and re.search(r', [0-9a-f]+$', ops):
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)
        br = bool(BR.match(mn))
        if mn == 'bl':
            mn = 'b'
        elif mn == 'blr':
            mn = 'br'
        elif mn == 'ret':
            mn, ops = 'br', 'x30'
        elif mn in ('ldapr', 'ldar', 'ldaxr', 'ldxr'):
            mn = 'ldr'
        elif mn in ('stlr', 'stxr', 'stlxr', 'cas', 'casal', 'ldadd', 'ldaddal', 'swp', 'swpal'):
            mn, ops = 'nop', ''
        ins[pc] = ('\t%s\t%s' % (mn, ops) if ops else '\t' + mn, br)
        owner[pc] = cur
        order.append(pc)
    return ins, owner, order, marker


def block(ins, start, maxlen=512):
    out, pc = [], start
    while pc in ins and len(out) < maxlen:
        text, br = ins[pc]
        out.append(text)
        pc += 4
        if br:
            break
    return out


def mca(lines, cpu, cache):
    key = (cpu, tuple(lines))
    if key in cache:
        return cache[key]
    src = '.Lt:\n' + '\n'.join(lines) + '\n'
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=100',
                        '-mattr=+aes,+dotprod,+rdm'], input=src, capture_output=True, text=True)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    v = int(m.group(1)) / 100.0 if m else float('nan')
    if not m:
        sys.stderr.write(r.stderr[:500])
    cache[key] = v
    return v


def main():
    argv = sys.argv[1:]
    top = 8
    if argv and argv[0] == '--top':
        top = int(argv[1])
        argv = argv[2:]
    binary = argv[0]
    ins, owner, order, marker = disasm(binary)
    if marker is None:
        sys.exit('no sync_mark in binary')
    p = subprocess.Popen(['qemu-aarch64', '-cpu', 'cortex-a55', '-d', 'exec,nochain'] + argv,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, bufsize=1 << 20)
    counts = collections.Counter()
    state, seen = 0, 0
    for line in p.stderr:
        if not line.startswith('Trace'):
            continue
        pc = int(line.split('[')[1].split('/')[1], 16)
        if pc == marker:
            seen += 1
            if seen == 1:
                state = 1
                continue
            if seen == 2:
                break
        if state:
            counts[pc] += 1
    p.kill()
    p.wait()
    cache = {}
    cpus = ['cortex-a55', 'cortex-a78', 'neoverse-n1']
    tot = dict((c, 0.0) for c in cpus)
    ninsn = 0
    rows = []
    for pc, n in counts.items():
        b = block(ins, pc)
        if not b:
            continue
        ninsn += n * len(b)
        c55, c78, cn1 = (mca(b, c, cache) for c in cpus)
        tot['cortex-a55'] += n * c55
        tot['cortex-a78'] += n * c78
        tot['neoverse-n1'] += n * cn1
        rows.append((n * c55, n * c78, n, len(b), owner.get(pc, '?'), pc))
    print('instructions %d  A55 cycles %.0f  A78 cycles %.0f  N1 cycles %.0f' %
          (ninsn, tot['cortex-a55'], tot['cortex-a78'], tot['neoverse-n1']))
    rows.sort(key=lambda r: -(r[0] if r[0] == r[0] else 0))
    for r in rows[:top]:
        print('  %-28s %#x  x%-8d %3d insn  A55 %10.0f  A78 %10.0f' % (r[4], r[5], r[2], r[3], r[0], r[1]))


if __name__ == '__main__':
    main()
