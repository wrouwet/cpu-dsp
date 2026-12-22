"""Reference vectors from Sionna's TurboEncoder (LTE polynomials, 3GPP QPP
interleaver, terminated). Lines: K info cw (Sionna's output order).
Usage: python tools/gen_turbo_vectors.py > test/vectors/turbo_sionna.txt"""
import numpy as np, torch
from sionna.phy.fec.turbo import TurboEncoder

rng = np.random.default_rng(3)
for K in (40, 48, 104, 512, 528, 1024, 1056, 2048, 2112, 4096, 4160, 6144):
    enc = TurboEncoder(gen_poly=("1011", "1101"), rate=1/3, terminate=True, interleaver_type="3GPP")
    u = rng.integers(0, 2, size=(1, K)).astype(np.float32)
    c = enc(torch.tensor(u)).numpy().astype(int)[0]
    print(K, "".join(map(str, u.astype(int)[0])), "".join(map(str, c)))
