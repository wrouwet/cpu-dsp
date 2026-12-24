#!/usr/bin/env python3
"""Model cycles per transform for cpu-dsp and ArmRAL, as markdown tables.

  mca_tables.py <build dir> [cache.json]

Traces build/fft_trace (cpu-dsp, kernels chosen as by default) and
build/armral_fft (bench/build_armral.sh) with tools/fft_mca.py for every
size/type below; results are cached so an interrupted run resumes.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CPUS = ['cortex-a55', 'cortex-a78', 'neoverse-n1']
POW2 = [128, 256, 512, 1024, 2048, 4096, 8192]
DFTS = [12, 36, 144, 300, 1200, 3240]
CASES = ([('cf32', n) for n in POW2 + DFTS] + [('cs16', n) for n in POW2 + DFTS] +
         [('rf32', n) for n in POW2] + [('rs16', n) for n in POW2])


def run(cmd):
    r = subprocess.run([sys.executable, os.path.join(HERE, 'fft_mca.py'), '--cpus', ','.join(CPUS)] + cmd,
                       capture_output=True, text=True)
    m = re.search(r'instructions (\d+) (.*)', r.stdout)
    if not m:
        return None
    vals = dict(zip(m.group(2).split()[0::2], m.group(2).split()[1::2]))
    return {'ins': int(m.group(1)), **{c: (int(vals[c]) if vals.get(c, 'None') != 'None' else None) for c in CPUS}}


def main():
    b = sys.argv[1]
    cache_f = sys.argv[2] if len(sys.argv) > 2 else os.path.join(b, 'mca_cache.json')
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    for ty, n in CASES:
        for lib in ('dsp', 'armral'):
            key = '%s %s %d' % (lib, ty, n)
            if key in cache:
                continue
            if lib == 'dsp':
                cache[key] = run([os.path.join(b, 'fft_trace'), ty, str(n)])
            elif ty in ('cf32', 'cs16', 'rf32'):
                cache[key] = run([os.path.join(b, 'armral_fft'), 'trace', 'armral', ty, str(n)])
            else:
                cache[key] = None
            json.dump(cache, open(cache_f, 'w'), indent=1)
            print(key, cache[key], file=sys.stderr)
    for ty in ('cf32', 'cs16', 'rf32', 'rs16'):
        print('\n| %s n | ' % ty + ' | '.join('%s cpu-dsp | %s ArmRAL | ratio' % (c, c) for c in CPUS) + ' |')
        print('|---:|' + '---:|---:|---:|' * len(CPUS))
        for t2, n in CASES:
            if t2 != ty:
                continue
            d, a = cache.get('dsp %s %d' % (ty, n)), cache.get('armral %s %d' % (ty, n))
            row = []
            for c in CPUS:
                dv = d and d.get(c)
                av = a and a.get(c)
                row += [str(dv) if dv else '-', str(av) if av else '-',
                        '%.2fx' % (av / dv) if dv and av else '-']
            print('| %d | ' % n + ' | '.join(row) + ' |')


if __name__ == '__main__':
    main()
