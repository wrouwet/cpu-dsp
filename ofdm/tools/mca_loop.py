#!/usr/bin/env python3
"""Steady-state cycles per iteration of the loops of one function with
llvm-mca (Cortex-A55 and Cortex-A78).

  ofdm/tools/mca_loop.py binary function [--all] [--show N]

Lists every backward branch of the function (a loop body = branch target
.. branch), with its instruction count and llvm-mca cycles per iteration
(200 iterations) for each CPU. --show N prints the body of loop N.
"""
import re
import subprocess
import sys
import tempfile
import os


def body_of(binary, func):
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    lines, on = [], False
    for l in dis.splitlines():
        m = re.match(r'^[0-9a-f]+ <(.*)>:$', l)
        if m:
            on = m.group(1) == func
            continue
        if on:
            m = re.match(r'^\s+([0-9a-f]+):\t(\S+)\s*(.*)$', l)
            if m:
                ops = re.sub(r'\s*//.*$', '', m.group(3))
                ops = re.sub(r'\s*<[^>]*>', '', ops)
                lines.append((int(m.group(1), 16), m.group(2), ops))
    return lines


def clean(mn, ops):
    if mn in ('b', 'bl') or mn.startswith('b.'):
        return '\t%s\t.Lt' % ('b' if mn == 'bl' else mn)
    if mn in ('cbz', 'cbnz'):
        return '\t%s\t%s, .Lt' % (mn, ops.split(',')[0])
    if mn in ('tbz', 'tbnz'):
        a = ops.split(',')
        return '\t%s\t%s,%s, .Lt' % (mn, a[0], a[1])
    if mn in ('adr', 'adrp'):
        return '\t%s\t%s, .Lt' % (mn, ops.split(',')[0])
    return '\t%s\t%s' % (mn, ops) if ops else '\t' + mn


def mca(text, cpu):
    with tempfile.TemporaryDirectory(dir=os.environ.get('OFDM_TRACE_DIR')) as td:
        p = os.path.join(td, 'l.s')
        open(p, 'w').write('.Lt:\n' + text + '\n')
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=200', p],
                           capture_output=True, text=True)
        m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
        return int(m.group(1)) / 200 if m else float('nan')


def main():
    a = sys.argv[1:]
    show = None
    if '--show' in a:
        i = a.index('--show'); show = int(a[i + 1]); del a[i:i + 2]
    binary, func = a[0], a[1]
    ins = body_of(binary, func)
    pcs = [p for p, _, _ in ins]
    loops = []
    for k, (pc, mn, ops) in enumerate(ins):
        if mn.startswith('b') and mn not in ('bl', 'blr', 'br', 'bic', 'bif', 'bit', 'bsl'):
            t = re.search(r'([0-9a-f]+)$', ops)
            if t:
                tgt = int(t.group(1), 16)
                if tgt < pc and tgt in pcs:
                    j = pcs.index(tgt)
                    loops.append((j, k))
    for n, (j, k) in enumerate(loops):
        text = '\n'.join(clean(mn, ops) for _, mn, ops in ins[j:k + 1])
        print('loop %d: %#x..%#x  %d instr  a55 %.2f  a78 %.2f cycles/iter' %
              (n, ins[j][0], ins[k][0], k - j + 1, mca(text, 'cortex-a55'), mca(text, 'cortex-a78')))
        if show == n:
            print(text)


if __name__ == '__main__':
    main()
