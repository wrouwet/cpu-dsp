#!/usr/bin/env python3
"""Cycles of one library call, from a qemu instruction trace fed to
llvm-mca (after cpu-fec's tools/a55_trace.py, but streaming: the trace
never touches the disk).

    trace_mca.py [--cpu cortex-a55,cortex-a78] binary args...

The binary (bench/trace_modem.c) calls marker() before and after the
call of interest. The executed instruction stream between the two calls
is fed to llvm-mca -mcpu=<cpu> as straight-line code (branches as plain
branches, no caches or branch prediction: a lower bound for the in-order
A55, an estimate for the out-of-order A78).
"""
import re
import subprocess
import sys


def disasm(binary):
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
    return ins, marker


def trace(argv, marker):
    p = subprocess.Popen(['qemu-aarch64', '-L', '/usr/aarch64-linux-gnu', '-cpu', 'cortex-a55',
                          '-one-insn-per-tb', '-d', 'exec,nochain', '-D', '/dev/stderr'] + argv,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    seq, state, seen = [], 0, 0
    for line in p.stderr:
        if not line.startswith('Trace'):
            continue
        pc = int(line.split('[')[1].split('/')[1], 16)
        if pc == marker:
            seen += 1
            if seen == 1:
                state = 1
                continue
            break
        if state:
            seq.append(pc)
    p.kill()
    p.wait()
    return seq


def mca(body, cpu):
    src = '.Lt:\n' + '\n'.join(body) + '\n'
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1', '-mattr=+aes'],
                       input=src, capture_output=True, text=True)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.stderr.write(r.stderr[:1000])
        return None
    return int(m.group(1))


def main():
    argv = sys.argv[1:]
    cpus = ['cortex-a55', 'cortex-a78', 'neoverse-n1']
    if argv and argv[0] == '--cpu':
        cpus = argv[1].split(',')
        argv = argv[2:]
    ins, marker = disasm(argv[0])
    seq = trace(argv, marker)
    body = [ins[pc] for pc in seq if pc in ins]
    print('instructions %d' % len(body), ' '.join('%s %s' % (c, mca(body, c)) for c in cpus))


if __name__ == '__main__':
    main()
