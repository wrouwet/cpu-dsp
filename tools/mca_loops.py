#!/usr/bin/env python3
"""Steady-state llvm-mca cycles of the loops in AArch64 assembly files.

For each function in the given .S/.s files, every loop `N:` ... `b.<cc> Nb`
(or cbnz/cbz/tbnz ... Nb) is fed to llvm-mca as a straight-line block
repeated many times; reported is cycles per iteration for each -mcpu.

  tools/mca_loops.py [-c cortex-a55,cortex-a78] [-f regex] file.S ...
"""
import argparse
import re
import subprocess
import sys


def loops(path):
    fn, body = None, []
    out = []
    lines = open(path).read().split('\n')
    for i, ln in enumerate(lines):
        m = re.match(r'^([A-Za-z_.$][\w.$]*):', ln)
        if m and not m.group(1).startswith('.L'):
            fn = m.group(1)
            continue
        m = re.match(r'^\s*(\d+|\.L\w+):', ln)
        if m and fn:
            lab = m.group(1)
            back = lab + 'b' if lab.isdigit() else lab
            for j in range(i + 1, min(len(lines), i + 4000)):
                t = lines[j].split('//')[0].strip()
                if re.match(r'^(b\.\w+|cbn?z|tbn?z)\s.*\b%s$' % re.escape(back), t):
                    blk = []
                    for k in range(i + 1, j + 1):
                        s = lines[k].split('//')[0].strip()
                        s = re.sub(r'^\d+:\s*', '', s)
                        if s and not s.startswith('.') and not s.endswith(':'):
                            blk.append(s)
                    out.append((fn, lab, blk))
                    break
                if re.match(r'^[A-Za-z_][\w.$]*:', lines[j]):
                    break
    return out


def text(blk):
    blk = [re.sub(r'\b(\d+b|\.L\w+)$', 'Lloop', x) if re.match(r'(b\.|cbn?z|tbn?z)', x) else x
           for x in blk]
    return 'Lloop:\n' + '\n'.join(blk) + '\n'


def mca(blk, cpu, iters=300):
    txt = text(blk)
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=%d' % iters],
                       input=txt, capture_output=True, text=True)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.stderr.write(r.stderr)
        return float('nan')
    return int(m.group(1)) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--cpus', default='cortex-a55,cortex-a78,neoverse-n1')
    ap.add_argument('-f', '--filter', default='')
    ap.add_argument('-d', '--dump', action='store_true', help='print the loop bodies instead')
    ap.add_argument('files', nargs='+')
    a = ap.parse_args()
    cpus = a.cpus.split(',')
    if not a.dump:
        print('%-28s %4s %5s ' % ('function', 'loop', 'insns') + ' '.join('%12s' % c for c in cpus))
    for f in a.files:
        for fn, lab, blk in loops(f):
            if a.filter and not re.search(a.filter, fn):
                continue
            if a.dump:
                print('// %s %s' % (fn, lab))
                print(text(blk))
                continue
            print('%-28s %4s %5d ' % (fn, lab, len(blk)) +
                  ' '.join('%12.2f' % mca(blk, c) for c in cpus))


if __name__ == '__main__':
    main()
