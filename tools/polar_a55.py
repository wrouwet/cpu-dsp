#!/usr/bin/env python3
"""End-to-end Cortex-A55 cost estimate for one polar decode: run
tools/polar_trace.c (static AArch64 build) under qemu with one instruction
per TB, keep the dynamic instruction stream between trace_begin() and
trace_end(), and feed it to llvm-mca -mcpu=cortex-a55 as straight-line
code (in chunks). Calls are modeled as their link-register write (llvm-mca
would charge 100 cycles each). Ignores branch mispredictions and cache
misses, so it is a lower bound on real cycles. Also prints the instruction count per
function.

Build: aarch64-linux-gnu-gcc -O3 -mcpu=cortex-a55 -static -Iinclude
       tools/polar_trace.c build-a64/libnr5g.a -o build-a64/polar_trace
polar_a55.py <polar_trace binary> <case> <L> [enc|miss] [--funcs] [--lines]
"""
import collections, re, subprocess, sys, tempfile, os

CHUNK = 20000

def symbols(binary):
    out = subprocess.run(['aarch64-linux-gnu-nm', '-n', '-S', binary], capture_output=True, text=True).stdout
    syms = []
    for ln in out.splitlines():
        p = ln.split()
        if len(p) == 4 and p[2] in 'tTwW':
            syms.append((int(p[0], 16), int(p[1], 16), p[3]))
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
        if mn in ('bl', 'blr'):              # llvm-mca gives calls 100 cycles;
            txt, mn = 'adr\tx30, .Lt', 'adr'  # model as the LR write they are
        # branch/literal targets -> a label
        if re.match(r'(b|bl|b\..*|cbz|cbnz|tbz|tbnz|adr|adrp|ldr|ldrsw|prfm)$', mn):
            txt = re.sub(r'(,\s*|\s+)([0-9a-f]+)$', r'\1.Lt', txt)
        ins[int(m.group(1), 16)] = txt
    return ins

def trace(binary, case, L, extra=()):
    with tempfile.TemporaryDirectory() as td:
        log = os.path.join(td, 'log')
        subprocess.run(['qemu-aarch64', '-cpu', 'cortex-a55', '-one-insn-per-tb', '-d', 'exec,nochain', '-D', log,
                        binary, str(case), str(L)] + list(extra), check=True, capture_output=True)
        pcs = []
        with open(log) as f:
            for ln in f:
                m = re.search(r'\[[0-9a-f]+/([0-9a-f]+)/', ln)
                if m:
                    pcs.append(int(m.group(1), 16))
    return pcs

def mca(lines):
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write('.Lt:\n' + '\n'.join(lines) + '\n')
        name = f.name
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a55', '-iterations=1',
                        name], capture_output=True, text=True)
    os.unlink(name)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.exit('llvm-mca failed: ' + r.stderr[:2000])
    return int(m.group(1))

def main():
    binary, case, L = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    syms = symbols(binary)
    addr = {n: a for a, s, n in syms}
    ins = disasm(binary)
    pcs = trace(binary, case, L, [a for a in sys.argv[4:] if a in ('enc', 'miss')])
    b = pcs.index(addr['trace_begin'])
    e = pcs.index(addr['trace_end'], b)
    seg = pcs[b + 2:e]                       # skip trace_begin's body (ret)
    lines = [ins[pc] for pc in seg]
    cyc = sum(mca(lines[i:i + CHUNK]) for i in range(0, len(lines), CHUNK))
    print(f'case {case} L {L}: {len(seg)} instructions, {cyc} cycles (llvm-mca A55)')
    if '--funcs' in sys.argv:
        import bisect
        starts = [a for a, s, n in syms]
        cnt = collections.Counter()
        for pc in seg:
            i = bisect.bisect_right(starts, pc) - 1
            cnt[syms[i][2]] += 1
        for n, c in cnt.most_common(25):
            print(f'  {c:8d} {100.0 * c / len(seg):5.1f}%  {n}')
    if '--lines' in sys.argv:                # needs a -g build
        pcc = collections.Counter(seg)
        addrs = sorted(pcc)
        out = subprocess.run(['aarch64-linux-gnu-addr2line', '-e', binary] + [hex(a) for a in addrs],
                             capture_output=True, text=True).stdout.splitlines()
        cnt = collections.Counter()
        for a, ln in zip(addrs, out):
            cnt[ln.split('/')[-1].split(' ')[0]] += pcc[a]
        for n, c in cnt.most_common(40):
            print(f'  {c:8d} {100.0 * c / len(seg):5.1f}%  {n}')

main()
