# O-RAN fronthaul U-plane compression

`dsp_fh_bfp_*` and `dsp_fh_mulaw_*` implement the user-plane IQ compression
methods of O-RAN WG4 CUS-plane (split 7.2x), Annex A.1 (block floating
point) and Annex A.2 (mu-law), per PRB of 12 resource elements.

## Data layout

Input/output: 24 `int16_t` per PRB, I0 Q0 I1 Q1 ... I11 Q11.

Compressed PRB, `dsp_fh_prb_bytes(w) = 1 + 3w` bytes:

| byte 0 | bytes 1 .. 3w |
|---|---|
| udCompParam: bits 3..0 exponent (BFP) or compShift (mu-law); bits 7..4 written 0, ignored on input | 24 mantissas of w bits, packed MSB first (network order), I before Q |

This is the byte stream of a PRB in a U-plane section with udCompHdr
signalling the method and width; the caller copies it into the section
(and puts compBitWidth into the upper nibble if its transport needs it).

## Block floating point (A.1), w = 1..16

```
maxValue = max( max_i x_i , |min_i x_i| - 1 )         over the 24 values
exponent = max(0, bitlen(maxValue) + 1 - w)            bitlen(0) = 0
m_i      = x_i >> exponent                              arithmetic shift (floor)
x'_i     = m_i << exponent                              decompression
```

`|min| - 1` is what makes -2^(w-1) representable without raising the
exponent (two's complement range). The NEON kernel gets the same exponent
from `16 - min(CLS(x_i)) - w` (count of leading sign bits). The
O-RAN SC fronthaul library's reference (`xran_bfp_ref.cpp`) uses `|min|`
instead, so for a PRB whose most negative value is exactly -2^k it picks
an exponent one higher; srsRAN and ArmRAL follow the formula above, and
this library is byte-identical to ArmRAL (below).

## mu-law (A.2), w = 4..14

```
a_i       = min(|x_i|, 32767)
compShift = min(w - 1, 14 - floor(log2(max_i a_i)))   (w - 1 when all are 0)
v         = a_i << compShift                          < 2^15
c         = round(v / 2^(15-w))                    if v <= 2^13
          = round(v / 2^(16-w)) + 2^(w-3)          if v <= 2^14
          = round(v / 2^(17-w)) + 2^(w-2)          otherwise
c_i       = sign(x_i) * min(c, 2^(w-1) - 1)       round = half up, sign(0) = +1

decompression, with v = min(|c_i|, 2^(w-1) - 1):
r         = v << (15-w)                            if v <= 2^(w-2)
          = (v << (16-w)) - 2^13                   if v <= 2^(w-2) + 2^(w-3)
          = (v << (17-w)) - 2^15                   otherwise
x'_i      = (sign(c_i) * r) >> compShift           arithmetic shift
```

## Verification

- `test/ref.c` implements both methods directly from the formulas
  (floating-point log2 for the exponent, `floor(x / 2^e)`, a bit-by-bit
  MSB-first packer). `test/test_fh` checks the library's portable and NEON
  paths against it byte for byte for every width (BFP 1, 2, 4, 6..10,
  12..16; mu-law 4..14), on Gaussian data at all levels, full-scale
  uniform data and edge values (+-2^k, 2^k - 1, -2^k - 1, -32768, 0), with
  67 PRBs per call (odd counts and the tail handling), and decompresses
  random compressed streams with every exponent and reserved bits set.
- `bench/armral_filt check`: the compressed bytes and the decompressed
  samples are identical to ArmRAL 26.10 for BFP 8/9/12/14 and mu-law
  8/9/14 (ArmRAL's widths), 1000 PRBs of mixed levels.

SQNR of a round trip, Gaussian I/Q at -12 dBFS rms (`test/test_fh`):

| w | 8 | 9 | 10 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| BFP SQNR (dB) | 36.1 | 42.0 | 48.5 | 61.0 | 67.1 | 74.4 | 83.1 | lossless |
| mu-law SQNR (dB) | 42.9 | 49.0 | 55.3 | 67.0 | 73.2 | 78.7 | - | - |

BFP truncates (floor), so its error has a -0.5 LSB mean; mu-law rounds and
spends its codes logarithmically, which gains about 6 dB at the same width
for Gaussian data at the cost of more arithmetic.

Cycle counts per PRB are in [performance.md](performance.md).
