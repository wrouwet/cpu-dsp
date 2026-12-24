#!/usr/bin/env python3
"""Print the llvm-mca dispatch cycle of each instruction of one iteration
(from the timeline view): mca_issue.py file.s [cpu] [iteration]"""
import re
import subprocess
import sys

src = sys.argv[1]
cpu = sys.argv[2] if len(sys.argv) > 2 else 'cortex-a55'
it = int(sys.argv[3]) if len(sys.argv) > 3 else 2
r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=%d' % (it + 1),
                    '-timeline', '-timeline-max-cycles=100000', '-mattr=+rdm', src],
                   capture_output=True, text=True).stdout
prev = None
base = None
for line in r.splitlines():
    m = re.match(r'^\[(\d+),(\d+)\]\s+(\S.*?)\s{2,}(\S.*)$', line)
    if not m or int(m.group(1)) != it:
        continue
    tl = line[10:]
    d = tl.find('D')
    if base is None:
        base = d
    print('%4d %+3d  %s' % (d - base, 0 if prev is None else d - prev, m.group(4)))
    prev = d
