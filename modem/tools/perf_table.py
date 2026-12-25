#!/usr/bin/env python3
"""Model cycles per symbol of every kernel (tools/trace_mca.py on
bench/trace_modem), as a markdown table: A55 / A78 / Neoverse-N1.

    perf_table.py <trace_modem binary> [nsym] [ops...]
"""
import subprocess
import sys

TOOL = __file__.replace('perf_table.py', 'trace_mca.py')
SCHEMES = ['bpsk', 'pi2bpsk', 'qpsk', '16qam', '64qam', '256qam', '1024qam', '8PSK 3/5', '16APSK 2/3',
           '32APSK 3/4', '2+4+2APSK 100/180', '4+12+16rbAPSK 2/3', '8+16+20+20APSK 7/9', '128APSK 135/180',
           '256APSK 116/180']
OPS = ['map_cs16', 'map_cf32', 'cs16_i8', 'cs16_i16', 'cf32_i8', 'cf32_i16', 'cs16_i8_sinr', 'descr_cs16_i8']


def main():
    binary = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    ops = sys.argv[3:] or OPS
    print('| scheme | ' + ' | '.join(ops) + ' |')
    print('|---|' + '---|' * len(ops))
    for s in SCHEMES:
        row = []
        for op in ops:
            out = subprocess.run([sys.executable, TOOL, binary, op, s, str(n)], capture_output=True, text=True).stdout
            f = out.split()
            try:
                c = [int(f[f.index(cpu) + 1]) / n for cpu in ('cortex-a55', 'cortex-a78', 'neoverse-n1')]
                row.append('%.2f / %.2f / %.2f' % tuple(c))
            except (ValueError, IndexError):
                row.append('-')
        print('| %s | %s |' % (s, ' | '.join(row)), flush=True)


if __name__ == '__main__':
    main()
