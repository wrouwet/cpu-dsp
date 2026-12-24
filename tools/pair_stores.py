#!/usr/bin/env python3
"""Apply a55sched.pair_stores to every loop body (`N:` .. `b.<cc> Nb`) of
generated assembly files in place. The generators run the same pass on
their output; this tool upgrades files generated before the pass existed.

  tools/pair_stores.py src/ldpc_dec_a55.S ...
"""
import re
import sys

from a55sched import pair_stores


def process(text):
    lines = text.split('\n')
    out, i = [], 0
    while i < len(lines):
        out.append(lines[i])
        m = re.match(r'^(\d+):\s*$', lines[i])
        if m:
            lab = m.group(1) + 'b'
            j = i + 1
            while j < len(lines) and not re.match(r'^\s*(b\.\w+|cbn?z|tbn?z)\s.*\b%s\s*$' % lab,
                                                   lines[j]):
                if re.match(r'^\S+:', lines[j]):
                    j = None
                    break
                j += 1
            if j is not None and j < len(lines):
                out += pair_stores(lines[i + 1:j])
                i = j
                continue
        i += 1
    return '\n'.join(out)


for f in sys.argv[1:]:
    s = open(f).read()
    open(f, 'w').write(process(s))
