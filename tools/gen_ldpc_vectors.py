"""Reference vectors from Sionna's LDPC5GEncoder (TS 38.212 encoding + rv0
rate matching + bit interleaving). Output lines: k n qm bg Z info cw (0/1 strings).
Usage: python tools/gen_ldpc_vectors.py > test/vectors/ldpc_sionna.txt"""
import numpy as np, torch
from sionna.phy.fec.ldpc import LDPC5GEncoder

rng = np.random.default_rng(1)
cases = [(40, 100, 2), (100, 300, 2), (292, 600, 4), (500, 700, 2), (561, 1200, 6),
         (640, 1500, 4), (1000, 1200, 8), (2000, 6000, 2), (3824, 5000, 4),
         (3840, 4404, 6), (4000, 12000, 2), (6000, 7000, 8), (8448, 9216, 6),
         (8448, 25344, 2), (1200, 2400, 1), (300, 330, 1), (24, 72, 2)]
for k, n, qm in cases:
    enc = LDPC5GEncoder(k, n, num_bits_per_symbol=qm if qm > 1 else None)
    u = rng.integers(0, 2, size=(1, k)).astype(np.float32)
    c = enc(torch.tensor(u)).numpy().astype(int)[0]
    bg = 1 if enc._bg == 'bg1' else 2
    print(k, n, qm, bg, enc._z, ''.join(map(str, u.astype(int)[0])), ''.join(map(str, c)))
