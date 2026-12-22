"""Reference vectors from Sionna's Polar5GEncoder.
uplink: UCI chain (CRC11, sub-block interleaving, rate matching, channel
interleaving), bit-exact to TS 38.212 per Sionna's documentation.
downlink: DCI structure with a plain CRC24C (no all-ones init, no RNTI).
Lines: ul|dl k n info cw.  Usage: python tools/gen_polar_vectors.py > test/vectors/polar_sionna.txt"""
import numpy as np, torch
from sionna.phy.fec.polar import Polar5GEncoder

rng = np.random.default_rng(7)
ul = [(20, 32), (20, 40), (24, 100), (30, 64), (40, 200), (64, 140), (100, 128), (100, 300),
      (120, 512), (200, 300), (200, 900), (300, 400), (359, 1088), (400, 1000), (500, 700),
      (700, 1000), (1000, 1050), (50, 1088), (32, 8 * 70), (77, 155)]
dl = [(12, 40), (16, 100), (20, 54), (31, 108), (40, 216), (56, 432), (64, 576), (100, 200),
      (100, 576), (140, 300), (140, 180), (24, 25 * 8), (60, 90), (39, 576)]
for ch, cases in (("ul", ul), ("dl", dl)):
    for k, n in cases:
        enc = Polar5GEncoder(k, n, channel_type="uplink" if ch == "ul" else "downlink")
        u = rng.integers(0, 2, size=(1, k)).astype(np.float32)
        c = enc(torch.tensor(u)).numpy().astype(int)[0]
        print(ch, k, n, "".join(map(str, u.astype(int)[0])), "".join(map(str, c)))
