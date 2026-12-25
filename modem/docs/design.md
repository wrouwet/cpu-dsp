# dsp_modem design notes

## Constellations from the standards

- **3GPP** (`tools/gen_nr_const.py` -> `src/nr_const.c`): the nested
  formula of TS 38.211 5.1.3-5.1.7. `test_modem` checks it against the
  level tables of TS 36.211 7.1 (16/64/256QAM) and the 1024QAM formula
  written out, BPSK and pi/2-BPSK against 5.1.1/5.1.2, and unit energy.
- **DVB** (`tools/gen_dvb_const.py` -> `src/dvb_const.c`, 49
  constellations): EN 302 307-1 defines 8PSK, 16APSK and 32APSK only by
  figures 10-12. The generator reads the label positions from the PDF's
  text layer (`pdftotext -bbox-layout`), sorts each ring's labels by angle
  and matches them to the ring's uniform angle grid (the best cyclic shift
  must leave every label within half a grid step of its point and beat any
  other shift clearly). Ring ratios come from Tables 9 and 10. EN 302 307-2
  gives its constellations as tables (label, ring, angle per quadrant;
  256APSK as ring and angle sub-labels; 8+8APSK 18/30 and 20/30, 256APSK
  20/30 and 22/30 as explicit points) plus ring-ratio tables per code
  identifier; all are parsed from the text. `test_modem` checks spot
  values from every table, frame-dependent ratios, and that the result
  matches the S2 figures (the same labels as other implementations derive,
  e.g. GNU Radio's DVB-S2 modulator). Note that 256APSK 20/30 has point
  pairs 2e-4 apart in the standard (e.g. labels 00001100 / 00001101): their
  distinguishing bit carries almost no information, as specified.

## Soft demapping: square QAM (exact max-log)

Per dimension, a Gray QAM with m bits per dimension has m bit planes
(I lanes and Q lanes are processed alike, so int16 lanes hold IQIQ...
and the LLR order falls out naturally). Plane 0 sees z0 = y, plane k sees
z_k = |z_{k-1}| - 2^(m-k) d (d = half the level spacing): each plane
splits a 2^(m-k)-level PAM into its lower and upper half. In each half the
nearest point to z is known (the far half's is its innermost level, the
near half's the level next to z), so the exact max-log metric difference is

    Delta = 4 d G,   G = sign(z) (J+1) (|z| - d J),   J = min(T, floor(|z| / 2d))

with T = 2^(m-k-1) - 1 slope changes (16QAM: T = 1, 0; 256QAM: 7, 3, 1,
0). T = 0 gives G = z, T = 1 gives G = 2z - clamp(z, -2d, 2d). LLR =
4 Delta / n0. This is max-log exactly; it is not the usual "simplified"
demapper (which uses slope 1 everywhere and is exact only for the last
plane: ArmRAL's, and many others').

cs16 kernel (int16 lanes, 8 symbols per iteration, U = 1-4 iterations
interleaved): input halved (Q3.12, so 2z cannot overflow; QPSK at full
scale), folds by SQABS/SQSUB, J by SQDMULH + shift, (J+1)(|z| - dJ) by
MLS/MLA with w clamped to 32767/(T+1) (only acts outside the
constellation; see below), the sign of T >= 3 planes applied as a negated
scale (one BSL), the scale as SQRDMULH by a per-block or per-symbol
mantissa with a SQSHL exponent, narrowing with saturation, ST2/ST3/ST4
interleaving (TBL for 1024QAM's five planes). cf32 kernel: the same in
float (FRINTM for J, FMLA/FMLS), FCVTNS, narrowing.

Limits of the cs16 path (documented in `src/demod_qam.c`): int8 LLRs are
exact (to rounding) whenever a clamped G saturates them, i.e. n0 <= d
(64QAM SNR >= 8.1 dB, 256QAM >= 11.2 dB) and n0 <= 0.75 d for the
1024QAM sign plane (>= 15.4 dB); below, only the largest LLRs of points
far out are capped. int16 LLRs saturate at a natural LLR of 32 d / n0.

## Soft demapping: PSK / APSK (exact max-log)

The metric to point s is m(s) = |s|^2 - 2 Re(x s*) (|x|^2 cancels). If
flipping label bit p mirrors every point about the imaginary axis and bit q
about the real axis (all S2X APSK, S2 16APSK, and 8PSK after rotating by
-pi/8; detected by the generator), the nearest point of any subset that
does not fix p or q lies in x's quadrant: with u = |x_re|, v = |x_im| only
the M/4 first-quadrant points are needed, plus m_k + 4 x_k u (other half
for bit p) and m_k + 4 y_k v (bit q). Exact max-log at about a quarter of
the work. S2 32APSK (points on the axes, no mirror bits) and 2+4+2APSK use
all points. Per-bit minima come from a min tree over the base points
(indexed by the remaining label bits, MSB first).

cs16 kernel: metrics in Q5.10 with SQRDMLSH/SQRDMLAH by element (one
coefficient vector x, y, E, 2x, 2y per point, one load), 8 symbols per
vector; outputs in a fixed kernel order (folded bits, p, q) permuted on
the store by TBL (ST2-ST4 via the stack for up to 4 bits), so the p/q
positions don't branch. cf32 kernel: FMLA by element, 4 symbols per
vector. Accuracy: one metric LSB is 1/(256 n0) LLR LSBs, so the cs16 path
is within about 1 LSB at the operating SNR and degrades as 1/n0 well
above it (256APSK at 34 dB: up to 17 LSB on the few unsaturated LLRs);
the cf32 path stays within 0.5 LSB.

## Accuracy

`test_modem -v` (log in `docs/accuracy_x86.txt`): maximum error against a
double-precision max-log demapper at the same scale, in LSB, and the mean
distance of the int8 output from exact log-MAP:

| scheme | SNR dB | cf32>i8 | cf32>i16 | cs16>i8 | cs16>i16 | mean vs log-MAP |
|---|---|---|---|---|---|---|
| QPSK | 6 | 0.50 | 0.50 | 0.55 | 0.55 | 0.26 |
| 16QAM | 12 | 0.50 | 0.50 | 0.58 | 0.61 | 0.31 |
| 64QAM | 18 | 0.50 | 0.50 | 0.56 | 0.61 | 0.28 |
| 256QAM | 24 | 0.50 | 0.50 | 0.67 | 0.81 | 0.24 |
| 1024QAM | 30 | 0.50 | 0.50 | 1.03 | 1.50 | 0.21 |
| 8PSK | 9 | 0.50 | 0.50 | 0.54 | 0.54 | 0.46 |
| 16APSK 2/3 | 3.49 / 2.50 / 1.38 | 4.75 / 3.20 / 1.31 | 0.50 | 0.59 | 0.59 | 0.49 |
| 32APSK 3/4 | 4.62 / 3.02 / 1.33 | 4.83 / 3.21 / 1.32 | 0.50 | 0.70 | 0.71 | 0.55 |
| 64APSK 7/9 | 18 | 0.50 | 0.50 | 0.98 | 0.98 | 0.50 |
| 256APSK 116/180 | 4.24 / 2.95 / 1.28 | 4.54 / 3.14 / 1.28 | 0.50 | 2.88 | 2.88 | 0.47 |

(int16: relative error scaled to 400 LSB for large values.) Max-log vs
log-MAP differs by a fraction of an LSB at the operating point and up to
2.5 LSB on average at low SNR for dense constellations; that is the
max-log approximation itself, which cpu-fec's min-sum decoders expect.

`bler_modem acc` (on aarch64 with ArmRAL): mean / max error vs exact
max-log, int8 at the same scale (ArmRAL with ulp = 512 n0 / d):

| scheme | SNR dB | this library (cs16) | ArmRAL 26.10 |
|---|---|---|---|
| QPSK | 12 | 0.02 / 1 | 0.62 / 1 (integer ulp) |
| 16QAM | 10 | 0.02 / 1 | 4.26 / 48 (24% of LLRs off by > 1) |
| 64QAM | 16 | 0.01 / 1 | 9.24 / 54 (41%) |
| 256QAM | 22 | 0.02 / 1 | 9.68 / 55 (40%) |

## End-to-end error rates

`test/bler_modem.c`, same frames and noise for every demapper; the float
reference is a double-precision max-log demapper rounded to the same int8
scale. NR: one LDPC code block, rate matching, mapping, AWGN, demapping,
rate recovery, decoding (10 iterations, offset 2). DVB: BCH + LDPC, bit
interleaver, mapping (50 iterations). Full logs: `docs/bler_x86.txt`.

| case | SNR dB | cs16 | cf32 | float ref |
|---|---|---|---|---|
| NR 16QAM A=8000 R=658/1024 | 8.5 / 8.6 / 8.7 | 0.834 / 0.541 / 0.212 | 0.834 / 0.548 / 0.207 | 0.834 / 0.548 / 0.207 |
| NR 64QAM A=8000 R=772/1024 | 15.4 / 15.5 / 15.6 | 0.709 / 0.394 / 0.165 | 0.702 / 0.405 / 0.167 | 0.701 / 0.405 / 0.167 |
| NR 256QAM A=8000 R=682/1024 | 18.3 / 18.4 / 18.5 | 0.835 / 0.590 / 0.309 | 0.818 / 0.596 / 0.307 | 0.818 / 0.596 / 0.307 |
| HARQ 16QAM: rv0 6.5 dB + rv2 7.0 dB | each alone 1.000 | combined 0.000 | 0.000 | 0.000 |
| HARQ 64QAM: rv0 13.5 dB + rv2 14.5 dB | each alone 1.000 | combined 0.000 | 0.000 | 0.000 |
| HARQ 256QAM: rv0 16.5 dB + rv2 17.5 dB | each alone 1.000 | combined 0.000 | 0.000 | 0.000 |
| DVB-S2 32APSK 3/4 normal | 12.6 | 0.230 | 0.215 | 0.215 |
| DVB-S2X 4+12+20+28APSK 132/180 | 14.6 | 0.850 | 0.850 | 0.850 |

1000 NR frames, 200 / 100 DVB frames per point (above 12.8 / 14.8 dB no
DVB frame failed). No measurable loss against the float demapper (the
cs16 differences are within the statistical spread, both signs); cf32 and
the float reference decide identically. The HARQ rows show the absolute
LLR scale at work: transmissions combine in `nr5g_ldpc_rate_recover`
exactly as float LLRs do. NR blocks count as decoded when the TB CRC
passes (see the note in `test/bler_modem.c`: the decoder's parity flag
also reports some correctly decoded blocks as not converged).

ArmRAL's threshold demapper at the same scale, under qemu, 300 frames
(`docs/bler_armral_qemu.txt`): 16QAM 0.860 / 0.553 / 0.167, 64QAM 0.690
/ 0.420 / 0.197, 256QAM 0.807 / 0.603 / 0.327 at the same points as the
table, against 0.867 / 0.543 / 0.180, 0.720 / 0.413 / 0.193, 0.827 /
0.627 / 0.327 here (cs16). Its large LLR errors fall on bits that
min-sum decoding clips anyway: no BLER difference is measurable with
cpu-fec's LDPC decoder at these rates. The difference is LLR fidelity
(table above), which matters for decoders and combiners that use LLR
magnitudes (log-MAP turbo, soft combining across unequal SNRs, MIMO
detection feedback).

## Performance model

llvm-mca (LLVM 21) on the dynamic instruction stream of one call, from a
qemu trace (`tools/trace_mca.py` on `bench/trace_modem.c`): every
instruction the call executes, including set-up and tails, as
straight-line code (no caches, no branch prediction: a lower bound for the
in-order A55, an estimate for the A78). LLVM 21's `-mcpu=cortex-a78` uses
the Cortex-A57 scheduling model, so Neoverse N1 (an A76-class core like
the A78) is given as a cross-check. 1024 symbols per call, cycles per
symbol, A55 / A78 / N1. ArmRAL is traced the same way.

| scheme | map_cs16 | map_cf32 | cs16_i8 | cs16_i16 | cf32_i8 | cf32_i16 | cs16_i8_sinr | descr_cs16_i8 |
|---|---|---|---|---|---|---|---|---|
| bpsk | 5.73 / 3.00 / 1.64 | 6.46 / 3.68 / 1.62 | 4.48 / 1.15 / 0.78 | 4.13 / 1.06 / 0.80 | 6.72 / 2.21 / 1.43 | 6.37 / 2.25 / 1.45 | 10.24 / 5.13 / 3.42 | 6.73 / 1.88 / 1.14 |
| pi2bpsk | 24.20 / 7.32 / 3.88 | 29.11 / 8.05 / 4.70 | 4.43 / 1.14 / 0.78 | 4.04 / 1.05 / 0.80 | 6.68 / 2.21 / 1.43 | 6.24 / 2.22 / 1.43 | 10.36 / 5.20 / 3.43 | 6.79 / 1.89 / 1.14 |
| qpsk | 1.61 / 0.94 / 0.59 | 4.98 / 1.96 / 1.24 | 2.86 / 0.83 / 0.68 | 2.24 / 0.97 / 0.71 | 4.98 / 1.84 / 1.26 | 4.29 / 1.99 / 1.33 | 9.65 / 4.64 / 3.23 | 7.01 / 2.21 / 1.44 |
| 16qam | 3.57 / 2.52 / 1.39 | 4.80 / 3.21 / 1.32 | 5.08 / 2.18 / 1.98 | 5.16 / 2.22 / 2.00 | 8.94 / 5.35 / 3.81 | 8.76 / 5.38 / 3.83 | 11.17 / 6.13 / 4.74 | 12.66 / 4.53 / 3.19 |
| 64qam | 4.50 / 3.00 / 1.31 | 4.72 / 3.17 / 1.29 | 8.68 / 4.63 / 3.85 | 9.32 / 4.77 / 3.87 | 14.88 / 10.91 / 7.56 | 14.83 / 10.91 / 7.48 | 17.45 / 9.06 / 7.39 | 19.65 / 7.98 / 5.55 |
| 256qam | 4.23 / 2.95 / 1.28 | 4.53 / 3.14 / 1.26 | 13.27 / 7.06 / 5.94 | 13.11 / 7.04 / 6.05 | 23.71 / 16.30 / 11.63 | 21.17 / 16.18 / 11.68 | 23.20 / 12.12 / 10.04 | 27.65 / 11.40 / 8.15 |
| 1024qam | 4.31 / 2.96 / 1.28 | 4.59 / 3.15 / 1.28 | 27.47 / 14.43 / 9.78 | 32.97 / 19.09 / 11.61 | 39.04 / 25.86 / 17.07 | 44.30 / 29.72 / 19.02 | 37.07 / 19.81 / 13.49 | 45.20 / 19.79 / 12.48 |
| 8PSK 3/5 | 3.90 / 2.58 / 1.42 | 5.06 / 3.27 / 1.36 | 11.72 / 4.49 / 4.00 | 11.01 / 4.37 / 3.72 | 20.18 / 10.44 / 6.93 | 19.65 / 10.48 / 7.01 | 16.64 / 6.77 / 5.83 | 18.00 / 6.46 / 5.02 |
| 16APSK 2/3 | 3.49 / 2.50 / 1.38 | 4.75 / 3.20 / 1.31 | 16.43 / 5.47 / 5.44 | 14.98 / 5.56 / 5.13 | 26.23 / 14.77 / 10.57 | 26.32 / 15.17 / 11.02 | 22.58 / 9.58 / 7.78 | 24.42 / 7.93 / 6.70 |
| 32APSK 3/4 | 4.62 / 3.02 / 1.33 | 4.83 / 3.21 / 1.32 | 45.39 / 18.81 / 13.57 | 47.06 / 21.95 / 14.87 | 90.93 / 50.75 / 34.56 | 80.87 / 53.53 / 31.61 | 52.03 / 22.12 / 16.45 | 54.96 / 21.73 / 15.06 |
| 2+4+2APSK 100/180 | 3.95 / 2.60 / 1.43 | 5.08 / 3.28 / 1.37 | 12.08 / 4.56 / 3.32 | 11.69 / 4.58 / 3.20 | 17.80 / 12.17 / 7.82 | 17.74 / 12.12 / 7.76 | 19.24 / 8.11 / 5.77 | 18.26 / 6.45 / 4.30 |
| 4+12+16rbAPSK 2/3 | 4.59 / 3.01 / 1.32 | 4.81 / 3.21 / 1.32 | 25.17 / 10.71 / 9.01 | 36.91 / 13.63 / 10.60 | 45.76 / 27.29 / 18.95 | 52.72 / 29.55 / 19.48 | 35.08 / 15.98 / 12.17 | 35.00 / 13.76 / 10.55 |
| 8+16+20+20APSK 7/9 | 4.42 / 2.98 / 1.30 | 4.68 / 3.16 / 1.29 | 42.71 / 16.38 / 14.52 | 56.38 / 21.25 / 16.83 | 90.37 / 50.92 / 36.57 | 96.26 / 53.82 / 37.24 | 50.10 / 20.61 / 17.79 | 54.19 / 19.92 / 16.33 |
| 128APSK 135/180 | 4.53 / 3.00 / 1.31 | 4.77 / 3.18 / 1.30 | 104.03 / 43.51 / 35.90 | 114.29 / 46.79 / 38.25 | 211.12 / 110.57 / 79.85 | 209.47 / 110.50 / 78.34 | 102.41 / 44.16 / 37.66 | 117.29 / 47.65 / 38.05 |
| 256APSK 116/180 | 4.24 / 2.95 / 1.28 | 4.54 / 3.14 / 1.28 | 212.63 / 99.10 / 79.38 | 231.51 / 105.25 / 83.28 | 669.97 / 272.30 / 190.84 | 664.53 / 269.00 / 187.18 | 217.14 / 99.51 / 80.89 | 227.49 / 103.62 / 81.68 |

ArmRAL 26.10 (NEON build), traced the same way, 1024 symbols:

| scheme | ArmRAL modulation (packed -> cs16) | ArmRAL demodulation (cs16 -> int8) |
|---|---|---|
| qpsk | 1.96 / 0.93 / 0.57 | 3.18 / 0.91 / 0.48 |
| 16qam | 5.90 / 2.12 / 0.82 | 4.58 / 1.80 / 1.12 |
| 64qam | 6.92 / 2.38 / 1.33 | 5.96 / 2.68 / 1.74 |
| 256qam | 5.42 / 2.12 / 1.45 | 7.87 / 3.33 / 2.49 |

Columns: `map_*` packed bits to symbols; `cs16_i8` etc. soft demapping
(input > output); `_sinr` with per-symbol SINR; `descr` with fused
descrambling (one extra pass over the LLRs in L1). The descriptor-level
set-up (scale computation, tables) is included in every number.

Reading: mapping (all QAM orders) and QPSK demapping are faster than
ArmRAL on the A55 model, mapping is within 10-30% of it on A78 / N1; ArmRAL's 16-256QAM demodulator is 1.1-1.8x faster,
because it computes the threshold approximation (one SABA + SQRDMULH per
plane) while the exact max-log needs the slope terms (about 10
instructions per T >= 3 plane). Neoverse N1 favours ArmRAL more than the
A78 model (two wide pipes hide its shorter dependency chains better).
For APSK no NEON reference exists; 16APSK costs about three times QPSK,
the folded 32-point shapes about 3x 16APSK, 256APSK about 15x.

## Cortex-A55 and Cortex-A78: one build

GCC with `-mcpu=cortex-a55`, except the APSK kernels, which use
`-mtune=cortex-a78` (same ISA): the A78 tuning spills fewer of the up to
64 live metric vectors and is faster on the A55 model too (256APSK cs16:
250 -> 182 cycles/symbol on A55, 117 -> 89 on A78). For the QAM kernels
the A78-tuned build was the same or slightly slower on both models, and
the unroll factor that is best for the A55 is also best (or within 3%)
for the A78. With no kernel where the best A55 and A78 code differ, there
is no run-time selection: nothing to go wrong under big.LITTLE migration.

## Tried and rejected

- **Slope-sum form** for T >= 3 planes (|z| + sum of (|z| - 2td)^+): two
  instructions per slope change, 14 for the 256QAM sign plane and 30 for
  1024QAM, against 6 for the (J+1)(|z| - dJ) form.
- **Float path for cs16** (convert, demap in float): half the lanes, twice
  the instructions for QAM.
- **cs16 at full scale** for all QAM: 2z overflows for |y| > 2, and LLRs
  of noisy outer points went wrong at low SNR (up to 26 LSB); halving the
  input costs one shift per vector.
- **1024QAM at quarter scale** (no w clamp inside the constellation): lost
  precision at 30-40 dB, where 1024QAM operates; half scale with the
  documented low-SNR cap is better.
- **APSK metrics in Q4.11** (one more bit): two more instructions per
  point for the mirrored metrics; Q5.10 is within 1 LSB at the operating
  SNRs.
- **SABA folds and a negated last-plane scale** for QAM: fewer
  instructions on paper, but the extra register moves and per-iteration
  negations made the A55 model slower; the last plane now takes C - |z|
  from the fold instead.
- **Full unrolling of every APSK loop**: the 128/256-point kernels spilled
  more and got slower; unrolled where the trace says it pays.
- **Run-time A55/A78 dispatch**: see above, no kernel needed it.

## Not done

- Generated, A55-scheduled assembly (cpu-fec's a55sched.py): the A55 model
  runs the QAM kernels at 0.7-0.8 IPC; the instruction bound is 25-35%
  lower.
- pi/2-BPSK mapping is scalar; mapping beyond 16 points goes through a
  table load per symbol (NEON label extraction).
