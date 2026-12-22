"""Es/N0 (QPSK, AWGN) at BLER = 1e-2 for the int8 decoder and float layered BP.
Runs build/bler_ldpc on a 0.1 dB grid and interpolates log10(BLER).
Usage: python3 tools/snr_table.py [frames] > docs/snr_table.md"""
import math, subprocess, sys

FR = int(sys.argv[1]) if len(sys.argv) > 1 else 400
CASES = [  # name, bg, K', E, grid start (dB)
    ("BG1 K'=8448 R=1/3", 1, 8448, 25344, -1.4),
    ("BG1 K'=8448 R=1/2", 1, 8448, 16896, 0.9),
    ("BG1 K'=8448 R=8/9", 1, 8448, 9504, 6.0),
    ("BG2 K'=3840 R=1/5", 2, 3840, 19200, -4.6),
    ("BG2 K'=1000 R=1/3", 2, 1000, 3000, -1.6),
    ("BG2 K'=500 R=2/3", 2, 500, 750, 2.4),
]

def run(bg, kp, e, lo, hi):
    out = subprocess.run(["build/bler_ldpc", str(bg), str(kp), str(e), "%.2f" % lo, "%.2f" % hi,
                          "0.1", str(FR), "10", "4", "2"], capture_output=True, text=True).stdout
    rows = [l.split() for l in out.splitlines() if l and not l.startswith("#")]
    return [(float(r[0]), float(r[1]), float(r[2])) for r in rows]

def cross(pts, col):
    for (s0, *b0), (s1, *b1) in zip(pts, pts[1:]):
        a, b = b0[col], b1[col]
        if a >= 1e-2 > b:
            if b <= 0:
                return s1
            la, lb = math.log10(max(a, 1e-9)), math.log10(b)
            return s0 + (s1 - s0) * (la + 2) / (la - lb)
    return None

print("| Code | int8 OMS (dB) | float BP (dB) | gap (dB) |")
print("|---|---|---|---|")
for name, bg, kp, e, lo in CASES:
    pts, s = [], lo
    while True:  # extend the grid until both decoders are below 1e-2
        pts += run(bg, kp, e, s, s + 0.5)
        s += 0.6
        if pts[-1][1] < 1e-2 and pts[-1][2] < 1e-2:
            break
        if s > lo + 6:
            break
    xi, xf = cross(pts, 0), cross(pts, 1)
    fmt = lambda x: "%.2f" % x if x is not None else "n/a"
    gap = "%.2f" % (xi - xf) if xi is not None and xf is not None else "n/a"
    print("| %s | %s | %s | %s |" % (name, fmt(xi), fmt(xf), gap), flush=True)
