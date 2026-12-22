"""Sionna reference BLER for the LTE turbo code (rate 1/3, terminated, 3GPP
interleaver), BPSK/AWGN. Usage: python tools/bler_turbo_sionna.py K lo hi step frames iters algo
(algo: map | maxlog)"""
import sys, numpy as np, torch
from sionna.phy.fec.turbo import TurboEncoder, TurboDecoder

K = int(sys.argv[1]); lo, hi, step = map(float, sys.argv[2:5]); frames, iters = int(sys.argv[5]), int(sys.argv[6])
algo = sys.argv[7]
enc = TurboEncoder(gen_poly=("1011", "1101"), rate=1/3, terminate=True, interleaver_type="3GPP")
dec = TurboDecoder(enc, num_iter=iters, algorithm=algo, hard_out=True)
print("# sionna K=%d %s iterations=%d frames=%d" % (K, algo, iters, frames))
snr = lo
while snr <= hi + 1e-9:
    sigma = np.sqrt(1.0 / (2 * 10 ** (snr / 10)))
    err = done = 0
    while done < frames:
        bs = min(200, frames - done)
        u = torch.randint(0, 2, (bs, K)).float()
        c = enc(u)
        y = (1 - 2 * c) + sigma * torch.randn_like(c)
        llr = 2 * y / sigma ** 2
        uh = dec(-llr)      # Sionna takes log(P(1)/P(0))
        err += int((uh != u).any(dim=1).sum()); done += bs
    print("%7.2f  %.5f" % (snr, err / frames), flush=True)
    snr += step
