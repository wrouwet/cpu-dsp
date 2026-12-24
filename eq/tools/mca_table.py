#!/usr/bin/env python3
"""Cycles per RE of dsp_eq_mimo for every configuration, end to end (one
library call traced under qemu and fed to llvm-mca, eq/tools/mca_trace.py),
for the Cortex-A55, Cortex-A78 and Neoverse-N1 models.

  eq/tools/mca_table.py <eq_bench (aarch64, static)> [n_re]

Set TMPDIR to a disk with room: the qemu exec log is about 100 bytes per
executed instruction. Prints a markdown table.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CFGS = [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (8, 2), (4, 3), (4, 4), (8, 4)]
# (label, algo, irc, sc_per_h)
MODES = [('ZF', 0, 0, 1), ('MMSE', 1, 0, 1), ('MMSE-IRC', 1, 1, 1), ('MMSE /4', 1, 0, 4), ('MMSE /12', 1, 0, 12)]


def trace(bench, args):
    r = subprocess.run([sys.executable, os.path.join(HERE, 'mca_trace.py'), bench, 'one'] + args,
                       capture_output=True, text=True)
    m = dict(re.findall(r'(cortex-a55|cortex-a78|neoverse-n1) (\d+)', r.stdout))
    return {k: int(v) for k, v in m.items()}


def main():
    bench = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 192
    print('| layers x rx | mode | A55 | A78 | N1 |')
    print('|---|---|---:|---:|---:|')
    for nr, nl in CFGS:
        for label, algo, irc, S in MODES:
            if nl == 1 and label == 'ZF':
                continue      # one layer: ZF = MMSE = MRC
            c = trace(bench, [str(nr), str(nl), str(algo), str(irc), str(S), str(n)])
            if not c:
                continue
            print('| %dx%d | %s | %.1f | %.1f | %.1f |' % (
                nl, nr, label if nl > 1 else ('MRC' if label == 'MMSE' else label),
                c['cortex-a55'] / n, c['cortex-a78'] / n, c['neoverse-n1'] / n), flush=True)


if __name__ == '__main__':
    main()
