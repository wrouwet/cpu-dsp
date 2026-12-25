#!/usr/bin/env python3
"""End-to-end cycle estimate of a code region with llvm-mca, for several
CPU models (eq/ copy of tools/a55_trace.py with --mcpu).

Runs a static AArch64 binary under qemu-aarch64 -cpu cortex-a55 (so libc
picks its A55 routines) with one instruction per
translation block and exec logging, cuts the executed PC stream between the
first two calls of the function `marker` that follow its first `skip`
calls, maps each PC to its instruction (objdump), and feeds the dynamic
instruction stream to llvm-mca -mcpu=cortex-a55 as one straight-line
block. Branch targets are irrelevant to the model and are replaced by a
label; calls and returns become plain branches. Caches and branch prediction are not modelled.

  eq/tools/mca_trace.py [--skip N] [--funcs] [--mcpu a,b,c] binary args...

Default models: cortex-a55, cortex-a78 and neoverse-n1. LLVM models the
Cortex-A78 with its Cortex-A57 scheduling model (3-wide, q-form FP ops as
two uops at 1 per cycle, FMLA latency 10), which understates the A78; the
Neoverse N1 model (A76-derived: two 128-bit FP pipes, FMLA latency 4) is a
closer proxy for the A78 and is reported next to it.

Prints instructions and cycles; --funcs adds a per-function instruction
count.
"""
import collections
import os
import re
import subprocess
import sys
import tempfile


def main():
    argv = sys.argv[1:]
    skip, funcs = 0, False
    mcpus = ['cortex-a55', 'cortex-a78', 'neoverse-n1']
    while argv and argv[0].startswith('--'):
        if argv[0] == '--skip':
            skip = int(argv[1])
            argv = argv[2:]
        elif argv[0] == '--mcpu':
            mcpus = argv[1].split(',')
            argv = argv[2:]
        elif argv[0] == '--funcs':
            funcs = True
            argv = argv[1:]
        else:
            sys.exit('unknown option ' + argv[0])
    binary = argv[0]
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, owner, marker = {}, {}, None
    cur = None
    for line in dis.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', line)
        if m:
            cur = m.group(2)
            if cur == 'marker':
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
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)     # literal loads
        # calls and returns as plain branches (llvm-mca charges 100 cycles
        # for a call); acquire loads as plain loads (no A55 sched class)
        if mn == 'bl':
            mn = 'b'
        elif mn == 'blr':
            mn = 'br'
        elif mn == 'ret':
            mn, ops = 'br', 'x30'
        elif mn in ('ldapr', 'ldar'):
            mn = 'ldr'
        ins[pc] = '\t%s\t%s' % (mn, ops) if ops else '\t' + mn
        owner[pc] = cur
    if marker is None:
        sys.exit('no marker function')
    with tempfile.TemporaryDirectory() as td:
        log = os.path.join(td, 'q.log')
        subprocess.run(['qemu-aarch64', '-cpu', 'cortex-a55', '-one-insn-per-tb', '-d', 'exec,nochain', '-D', log] +
                       argv, stdout=subprocess.DEVNULL)
        seq, state, seen = [], 0, 0
        with open(log) as f:
            for line in f:
                if not line.startswith('Trace'):
                    continue
                pc = int(line.split('[')[1].split('/')[1], 16)
                if pc == marker:
                    seen += 1
                    if seen == skip + 1:
                        state = 1
                        continue
                    if seen == skip + 2:
                        break
                if state:
                    seq.append(pc)
        # drop the ret of marker and the call sequence back
        body = [ins[pc] for pc in seq if pc in ins]
        src = os.path.join(td, 't.s')
        with open(src, 'w') as f:
            f.write('.Lt:\n' + '\n'.join(body) + '\n')
        out = ['instructions %d' % len(body)]
        for mc in mcpus:
            r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + mc, '-iterations=1',
                                '-mattr=+aes', src], capture_output=True, text=True)
            cyc = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
            if not cyc:
                sys.stderr.write(r.stderr[:2000])
            out.append('%s %s' % (mc, cyc.group(1) if cyc else '?'))
        print(' '.join(out))
        if funcs:
            cnt = collections.Counter(owner[pc] for pc in seq if pc in owner)
            for k, v in cnt.most_common(15):
                print('  %-32s %d' % (k, v))


if __name__ == '__main__':
    main()
