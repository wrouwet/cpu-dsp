#!/usr/bin/env python3
"""Cycle estimate of a code region on Cortex-A55 and Cortex-A78 with llvm-mca.

Like tools/a55_trace.py (cpu-fec): runs a static AArch64 binary under
qemu-aarch64 with exec logging, cuts the executed PC stream between the
first two calls of `marker` after `--skip N` calls, maps PCs to their
instructions and feeds the dynamic stream to llvm-mca as one straight-line
block, once per -mcpu. Caches and branch prediction are not modelled.

  ofdm/tools/mca_trace.py [--skip N] [--cpu a55,a78] [--units U] binary args...

Prints instructions, cycles per CPU, and cycles per unit when --units is
given (bits, REs, samples ...).
"""
import os
import re
import subprocess
import sys
import tempfile

CPUS = {'a55': 'cortex-a55', 'a78': 'cortex-a78', 'n1': 'neoverse-n1'}


def disassemble(binary):
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, marker = {}, None
    for line in dis.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', line)
        if m:
            if m.group(2) == 'marker':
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
        if mn == 'bl':
            mn = 'b'
        elif mn == 'blr':
            mn = 'br'
        elif mn == 'ret':
            mn, ops = 'br', 'x30'
        elif mn in ('ldapr', 'ldar'):
            mn = 'ldr'
        ins[pc] = '\t%s\t%s' % (mn, ops) if ops else '\t' + mn
    if marker is None:
        sys.exit('no marker function')
    return ins, marker


def trace(binary, args, marker, skip):
    # The exec log grows by ~100 bytes per executed instruction: keep it on
    # disk next to the binary (not on a RAM /tmp) and delete it right away.
    tdir = os.environ.get('OFDM_TRACE_DIR', os.path.dirname(os.path.abspath(binary)))
    with tempfile.TemporaryDirectory(dir=tdir) as td:
        log = os.path.join(td, 'q.log')
        subprocess.run(['qemu-aarch64', '-L', '/usr/aarch64-linux-gnu', '-cpu', 'cortex-a55',
                        '-one-insn-per-tb', '-d', 'exec,nochain', '-D', log, binary] + args,
                       stdout=subprocess.DEVNULL)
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
    return seq


def mca(body, cpu):
    with tempfile.TemporaryDirectory(dir=os.environ.get('OFDM_TRACE_DIR')) as td:
        src = os.path.join(td, 't.s')
        with open(src, 'w') as f:
            f.write('.Lt:\n' + '\n'.join(body) + '\n')
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1',
                            '-mattr=+aes', src], capture_output=True, text=True)
        cyc = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
        if not cyc:
            sys.stderr.write(r.stderr[:2000])
            return None
        return int(cyc.group(1))


def main():
    argv = sys.argv[1:]
    skip, cpus, units = 0, ['a55', 'a78'], None
    while argv and argv[0].startswith('--'):
        if argv[0] == '--skip':
            skip = int(argv[1]); argv = argv[2:]
        elif argv[0] == '--cpu':
            cpus = argv[1].split(','); argv = argv[2:]
        elif argv[0] == '--units':
            units = float(argv[1]); argv = argv[2:]
        else:
            sys.exit('unknown option ' + argv[0])
    os.environ.setdefault('OFDM_TRACE_DIR', os.path.dirname(os.path.abspath(argv[0])))
    ins, marker = disassemble(argv[0])
    seq = trace(argv[0], argv[1:], marker, skip)
    body = [ins[pc] for pc in seq if pc in ins]
    out = ['instructions %d' % len(body)]
    for c in cpus:
        cyc = mca(body, CPUS[c])
        s = '%s %s cycles' % (c, cyc)
        if units and cyc:
            s += ' (%.4f per unit)' % (cyc / units)
        out.append(s)
    print('  '.join(out))


if __name__ == '__main__':
    main()
