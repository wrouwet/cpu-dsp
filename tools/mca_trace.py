#!/usr/bin/env python3
"""End-to-end cycle estimate of one library call with llvm-mca, for several
core models at once (generalises tools/polar_a55.py).

Runs a static AArch64 binary (tools/fec_trace.c, tools/polar_trace.c, or
anything with noinline trace_begin()/trace_end() markers) under
qemu-aarch64 with one instruction per translation block and exec logging,
keeps the dynamic instruction stream between the markers and feeds it to
llvm-mca as straight-line code, in chunks. Calls are modelled as their
link-register write (llvm-mca would charge 100 cycles each). Branch
mispredictions and cache misses are ignored, so this is a lower bound.

  mca_trace.py [--qcpu cortex-a55] [--mcpu cortex-a55,cortex-a78]
               [--env K=V ...] [--funcs] binary args...

--qcpu selects the core qemu emulates (MIDR, and libc's string routines);
--env passes variables to the traced program (e.g. CPUFEC_CORE=a78).

Note: LLVM 21 schedules -mcpu=cortex-a78 (and a76) with its Cortex-A57
model (3-wide, one load and one store pipe, 128-bit stores as 3 uops);
-mcpu=neoverse-n1 uses a model of the A76-derived N1, a closer relative of
the A78. See docs/design.md.
"""
import argparse
import bisect
import collections
import os
import re
import subprocess
import sys
import tempfile

CHUNK = 20000


def symbols(binary):
    out = subprocess.run(['aarch64-linux-gnu-nm', '-n', '-S', binary], capture_output=True,
                         text=True).stdout
    syms = []
    for ln in out.splitlines():
        p = ln.split()
        if len(p) == 4 and p[2] in 'tTwW':
            syms.append((int(p[0], 16), int(p[1], 16), p[3]))
        elif len(p) == 3 and p[1] in 'tTwW':
            syms.append((int(p[0], 16), 0, p[2]))
    return syms


def disasm(binary):
    out = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True).stdout
    ins = {}
    for ln in out.splitlines():
        m = re.match(r'\s*([0-9a-f]+):\s+(\S.*)$', ln)
        if not m:
            continue
        txt = m.group(2).split('//')[0].split(';')[0].strip()
        txt = re.sub(r'\s*<[^>]*>', '', txt)
        mn = txt.split()[0] if txt else ''
        if mn in ('bl', 'blr'):
            txt, mn = 'adr\tx30, .Lt', 'adr'
        elif mn == 'ret':
            txt, mn = 'br\tx30', 'br'
        elif mn in ('ldapr', 'ldar', 'ldaxr', 'ldxr'):
            txt = 'ldr' + txt[len(mn):]
        elif mn in ('stlr', 'stlxr', 'stxr'):
            txt = 'nop'
        if re.match(r'(b|b\..*|cbz|cbnz|tbz|tbnz|adr|adrp|ldr|ldrsw|prfm)$', mn):
            txt = re.sub(r'(,\s*|\s+)([0-9a-f]+)$', r'\1.Lt', txt)
        ins[int(m.group(1), 16)] = txt
    return ins


def trace(binary, args, qcpu, env):
    e = dict(os.environ)
    e.update(env)
    with tempfile.TemporaryDirectory() as td:
        log = os.path.join(td, 'log')
        subprocess.run(['qemu-aarch64', '-cpu', qcpu, '-one-insn-per-tb', '-d', 'exec,nochain',
                        '-D', log, binary] + list(args), check=True, capture_output=True, env=e)
        pcs = []
        with open(log) as f:
            for ln in f:
                m = re.search(r'\[[0-9a-f]+/([0-9a-f]+)/', ln)
                if m:
                    pcs.append(int(m.group(1), 16))
    return pcs


def mca(lines, cpu):
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write('.Lt:\n' + '\n'.join(lines) + '\n')
        name = f.name
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1',
                        '-mattr=+aes,+sha2,+crc', '-skip-unsupported-instructions=parse-failure',
                        name], capture_output=True, text=True)
    os.unlink(name)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.exit('llvm-mca failed: ' + r.stderr[:2000])
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qcpu', default='cortex-a55')
    ap.add_argument('--mcpu', default='cortex-a55,cortex-a78')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--funcs', action='store_true')
    ap.add_argument('binary')
    ap.add_argument('args', nargs='*')
    a = ap.parse_args()
    env = dict(x.split('=', 1) for x in a.env)
    syms = symbols(a.binary)
    addr = {n: s for s, z, n in syms}
    ins = disasm(a.binary)
    pcs = trace(a.binary, a.args, a.qcpu, env)
    b = pcs.index(addr['trace_begin'])
    e = pcs.index(addr['trace_end'], b)
    seg = pcs[b + 2:e]                       # skip trace_begin's body (ret)
    lines = [ins[pc] for pc in seg]
    res = []
    for cpu in a.mcpu.split(','):
        cyc = sum(mca(lines[i:i + CHUNK], cpu) for i in range(0, len(lines), CHUNK))
        res.append('%s %d' % (cpu, cyc))
    print('%s: %d instructions; cycles: %s' % (' '.join(a.args), len(seg), ', '.join(res)))
    if a.funcs:
        starts = [s for s, z, n in syms]
        cnt = collections.Counter()
        for pc in seg:
            i = bisect.bisect_right(starts, pc) - 1
            cnt[syms[i][2]] += 1
        for n, c in cnt.most_common(20):
            print(f'  {c:8d} {100.0 * c / len(seg):5.1f}%  {n}')


if __name__ == '__main__':
    main()
