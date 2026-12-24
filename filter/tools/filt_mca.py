#!/usr/bin/env python3
"""End-to-end cycle estimate of one library call with llvm-mca.

Runs a static AArch64 binary (tools/filt_trace.c, or bench/armral_filt.c
for ArmRAL) under qemu-aarch64 with one instruction per translation block
and exec logging through a FIFO, keeps the PCs executed between the two
calls of `marker`, maps them to instructions (objdump) and feeds that
dynamic instruction stream to llvm-mca as one straight-line block, once per
-mcpu. Branches become branches to one label, calls and returns plain
branches. Caches and branch prediction are not modelled. (The method of
the cpu-fec tools/a55_trace.py.)

  filt_mca.py [--cpus cortex-a55,cortex-a78] [--div N] [--funcs] binary args...

Prints the dynamic instruction count and the cycles per CPU model, and,
with --div N, cycles / N (per sample, per PRB, ...).
"""
import collections
import os
import re
import subprocess
import sys
import tempfile


def disasm(binary):
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, marker, owner, cur = {}, None, {}, None
    for line in dis.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', line)
        if m:
            cur = m.group(2)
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
        owner[pc] = cur
    if marker is None:
        sys.exit('no marker function')
    return ins, marker, owner


def trace(binary, args):
    ins, marker, owner = disasm(binary)
    seq = []
    with tempfile.TemporaryDirectory(dir=os.environ.get('MCA_TMP')) as td:
        fifo = os.path.join(td, 'q.fifo')
        os.mkfifo(fifo)
        q = subprocess.Popen(['qemu-aarch64', '-cpu', 'cortex-a55', '-one-insn-per-tb',
                              '-d', 'exec,nochain', '-D', fifo, binary] + args,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state, seen = 0, 0
        with open(fifo) as f:
            for line in f:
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
        q.kill()
        q.wait()
    global FUNCS
    FUNCS = collections.Counter(owner[pc] for pc in seq if pc in owner)
    global BYFUNC
    BYFUNC = collections.defaultdict(list)
    for pc in seq:
        if pc in ins:
            BYFUNC[owner[pc]].append(ins[pc])
    return [ins[pc] for pc in seq if pc in ins]


def mca(body, cpu):
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False, dir=os.environ.get('MCA_TMP')) as f:
        f.write('.Lt:\n' + '\n'.join(body) + '\n')
        src = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1',
                            '-mattr=+rdm,+dotprod', src], capture_output=True, text=True)
    finally:
        os.unlink(src)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.stderr.write(r.stderr[:2000])
        return None
    return int(m.group(1))


def main():
    argv = sys.argv[1:]
    cpus, div, funcs = ['cortex-a55', 'cortex-a78'], None, False
    while argv and argv[0].startswith('--'):
        if argv[0] == '--cpus':
            cpus = argv[1].split(',')
            argv = argv[2:]
        elif argv[0] == '--funcs':
            funcs = True
            argv = argv[1:]
        elif argv[0] == '--div':
            div = float(argv[1])
            argv = argv[2:]
        else:
            sys.exit('unknown option ' + argv[0])
    body = trace(argv[0], argv[1:])
    out = ['instructions %d' % len(body)]
    for c in cpus:
        cy = mca(body, c)
        out.append('%s %s' % (c, cy) + (' (%.3f)' % (cy / div) if div and cy else ''))
    print(' '.join(out))
    if funcs:
        for k, v in FUNCS.most_common(12):
            print('  %-36s %7d instructions, %s cycles alone' % (k, v, mca(BYFUNC[k], cpus[0])))


if __name__ == '__main__':
    main()
