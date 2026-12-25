"""Independent Gold-sequence vectors from Sionna (sionna.phy.nr.utils.
generate_prng_seq):  python3 ofdm/tools/gen_seq_vectors.py > ofdm/test/vectors/gold_sionna.txt
Format per line: c_init length bits(0/1 string)."""
import numpy as np
from sionna.phy.nr.utils import generate_prng_seq

rng = np.random.default_rng(38211)
cases = [(0, 64), (1, 100), (0x7fffffff, 1000), (12345, 31), (65535 * 2**15 + 1007, 4096)]
cases += [(int(rng.integers(0, 2**31)), int(rng.integers(1, 4000))) for _ in range(20)]
for c_init, n in cases:
    s = generate_prng_seq(n, c_init)
    print(c_init, n, "".join(str(int(b)) for b in s))
