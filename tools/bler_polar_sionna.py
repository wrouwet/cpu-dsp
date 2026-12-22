"""Sionna reference BLER for 5G polar (Polar5GEncoder + Polar5GDecoder, SCL,
list 8) over BPSK/AWGN. Usage: python tools/bler_polar_sionna.py ul|dl A E lo hi step frames"""
import sys, numpy as np, torch
from sionna.phy.fec.polar import Polar5GEncoder, Polar5GDecoder

ch, A, E = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lo, hi, step, frames = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
enc = Polar5GEncoder(A, E, channel_type="uplink" if ch == "ul" else "downlink")
dec = Polar5GDecoder(enc, dec_type="SCL", list_size=8)
print("# sionna %s A=%d E=%d SCL L=8 frames=%d" % (ch, A, E, frames))
snr = lo
while snr <= hi + 1e-9:
    sigma = np.sqrt(1.0 / (2 * 10 ** (snr / 10)))
    err, done = 0, 0
    while done < frames:
        bs = min(1000, frames - done)
        u = torch.randint(0, 2, (bs, A)).float()
        c = enc(u)
        y = (1 - 2 * c) + sigma * torch.randn_like(c)
        # Sionna's decoder takes log(P(1)/P(0)): the negated channel LLR.
        uh = dec(-2 * y / sigma ** 2)
        err += int((uh != u).any(dim=1).sum())
        done += bs
    print("%7.2f  %.5f" % (snr, err / frames), flush=True)
    snr += step
