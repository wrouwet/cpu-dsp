#!/usr/bin/env python3
"""llvm-mca on the loops of a function in a binary (e.g. ArmRAL's
armral_demodulation in libarmral.a), for comparisons without sources.

    mca_objdump.py <lib.a|obj> <function> [--cpu cortex-a55,cortex-a78]

Disassembles the function (aarch64-linux-gnu-objdump), finds every loop
(backward branch), and prints its size and llvm-mca cycles per iteration.
"""
import argparse
import re
import subprocess


def disasm(lib, fn):
    out = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', lib],
                         capture_output=True, text=True).stdout
    m = re.search(r'^[0-9a-f]+ <%s>:\n(.*?)(?:\n\n|\Z)' % re.escape(fn), out, re.S | re.M)
    ins = []
    for l in m.group(1).split('\n'):
        mm = re.match(r'\s*([0-9a-f]+):\s+(.*)$', l)
        if mm:
            ins.append((int(mm.group(1), 16), mm.group(2).split('//')[0].strip()))
    return ins


def loops(ins):
    res = []
    for i, (a, t) in enumerate(ins):
        m = re.match(r'(b\.\w+|b|cbnz|cbz|tbnz|tbz)\s+.*?([0-9a-f]+) <', t)
        if m:
            tgt = int(m.group(2), 16)
            if tgt <= a:
                j = next(k for k, (b, _) in enumerate(ins) if b == tgt)
                res.append((j, i))
    return res


def body_text(ins, j, i):
    lines = []
    for a, t in ins[j:i + 1]:
        t = re.sub(r'\s+([0-9a-f]+) <[^>]*>', r' .Lx', t)   # branch targets
        lines.append(t)
    return '.Lx:\n' + '\n'.join(lines) + '\n'


def mca(src, cpu):
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=200'],
                       input=src, capture_output=True, text=True)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    return int(m.group(1)) / 200.0 if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lib')
    ap.add_argument('fn')
    ap.add_argument('--cpu', default='cortex-a55,cortex-a78,neoverse-n1')
    ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    ins = disasm(a.lib, a.fn)
    for j, i in loops(ins):
        src = body_text(ins, j, i)
        c = [mca(src, cpu) for cpu in a.cpu.split(',')]
        print('loop 0x%x-0x%x: %3d instr, cycles/iter %s' % (ins[j][0], ins[i][0], i - j + 1,
              ' '.join('%s=%.2f' % (cpu, v) for cpu, v in zip(a.cpu.split(','), c) if v)))
        if a.show:
            print(src)


if __name__ == '__main__':
    main()
