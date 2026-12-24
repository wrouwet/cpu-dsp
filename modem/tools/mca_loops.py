#!/usr/bin/env python3
"""llvm-mca cycles per symbol of the modem kernels' main loops.

    mca_loops.py [--cc aarch64-linux-gnu-gcc] [--cpu cortex-a55,cortex-a78] [filter]

Compiles tools/mca_kernels.c (one wrapper per kernel variant) to assembly
for each -mcpu, takes the outermost loop of every wrapper (the 8-symbol
kernel loop) and runs llvm-mca -mtriple=aarch64 -mcpu=<cpu> on it as a
steady-state loop. Prints cycles per symbol (loop cycles / 8).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SYMS = {}   # symbols per loop iteration (default 8)


def compile_asm(cc, cpu, extra):
    fd, out = tempfile.mkstemp(suffix='.s')
    os.close(fd)
    cmd = [cc, '-O3', '-mcpu=' + cpu, '-ffp-contract=off', '--param=aarch64-ldp-policy=never', '-S', '-o', out,
           '-I', os.path.join(ROOT, 'include'), '-I', os.path.join(ROOT, 'src'),
           os.path.join(HERE, 'mca_kernels.c')] + extra
    subprocess.run(cmd, check=True)
    txt = open(out).read()
    os.unlink(out)
    return txt


def functions(asm):
    funcs = {}
    cur = None
    for line in asm.split('\n'):
        m = re.match(r'^([A-Za-z_][\w.]*):', line)
        if m and not m.group(1).startswith('.L'):
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is not None:
            if line.strip().startswith('.size'):
                cur = None
                continue
            funcs[cur].append(line)
    return funcs


BR = re.compile(r'^\s+(b\.?\w*|cbnz|cbz|tbnz|tbz)\s+(?:\w+,\s*)*(?:#\d+,\s*)?(\.L\w+)')


VEC = re.compile(r'\bv\d+\.(?:8h|4s|16b|8b|4h|2s|h\[|s\[)|\{v\d+')


def outer_loop(lines):
    """The kernel loop: among loops (conditional backward branches), the
    smallest one holding at least 90% of the most vector instructions any
    loop holds (larger spans are set-up code wrapped around it)."""
    labels = {}
    for i, l in enumerate(lines):
        m = re.match(r'^(\.L\w+):', l)
        if m:
            labels[m.group(1)] = i
    spans = []
    for i, l in enumerate(lines):
        m = BR.match(l)
        if m and m.group(1) != 'b' and m.group(2) in labels and labels[m.group(2)] < i:
            j = labels[m.group(2)]
            spans.append((sum(1 for x in lines[j:i + 1] if VEC.search(x)), i - j, j, i))
    if not spans:
        return None
    top = max(sp[0] for sp in spans)
    cand = [sp for sp in spans if sp[0] >= 0.9 * top]
    _, _, j, i = min(cand, key=lambda sp: sp[1])
    body = []
    for l in lines[j:i + 1]:
        s = l.strip()
        if not s or s.startswith('.') or s.endswith(':') or s.startswith('//'):
            continue
        body.append(s)
    return body


def mca(body, cpu):
    body = [re.sub(r'0xffffffffffffff([0-9a-f]{2})\b', r'0x\1', l) for l in body]
    src = '\n'.join(body) + '\n'
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=200'],
                       input=src, capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr.strip().split('\n')[0]
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    n = re.search(r'Instructions:\s+(\d+)', r.stdout)
    return int(m.group(1)) / 200.0, int(n.group(1)) // 200


def unroll_of(fn, default):
    """Blocks of 8 symbols per loop iteration, from the kernels' macros."""
    src = open(os.path.join(ROOT, 'src', 'demod_qam.c')).read()
    m = re.match(r'q(16|f)_(\d)_', fn)
    if m:
        d = re.search(r'#define QU%s_%s (\d+)' % ('16' if m.group(1) == '16' else 'F', m.group(2)), src)
        if d:
            return int(d.group(1))
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cc', default='aarch64-linux-gnu-gcc')
    ap.add_argument('--cpu', default='cortex-a55,cortex-a78,neoverse-n1')
    ap.add_argument('--cflags', default='')
    ap.add_argument('--unroll', type=int, default=1, help='blocks of 8 symbols per loop iteration')
    ap.add_argument('filter', nargs='?', default='')
    a = ap.parse_args()
    cpus = a.cpu.split(',')
    res = {}
    for cpu in cpus:
        asm = compile_asm(a.cc, cpu, a.cflags.split()) + compile_asm(a.cc, cpu, a.cflags.split() + ['-DMCA_APSK'])
        for f, lines in functions(asm).items():
            if a.filter not in f:
                continue
            body = outer_loop(lines)
            if body is None:
                continue
            c, n = mca(body, cpu)
            res.setdefault(f, {})[cpu] = (c, n)
    print('%-22s' % 'kernel' + ''.join('%14s' % c for c in cpus) + '   (cycles/symbol; instr/loop)')
    for f in sorted(res):
        row = '%-22s' % f
        for cpu in cpus:
            c, n = res[f].get(cpu, (None, None))
            row += '%14s' % ('%.2f (%d)' % (c / (8 * unroll_of(f, a.unroll)), n) if c else '-')
        print(row)


if __name__ == '__main__':
    main()
