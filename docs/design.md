# Design notes

## Code

5G NR LDPC, TS 38.212 §5.3.2. Base graph 1: 46 × 68, 316 non-zeros,
K = 22Z. Base graph 2: 42 × 52, 197 non-zeros, K = 10Z. Lifting sizes
Z = a·2^j, a ∈ {2,3,5,7,9,11,13,15}, Z ≤ 384. The first 2Z systematic bits
are punctured. Columns past the core (BG1: 26, BG2: 14) are degree-1 parity.

## Algorithm

Layered offset min-sum (OMS), one base-graph row = one layer of Z checks.
int8 LLRs with saturating arithmetic; offset and saturation limits tuned
against a float layered BP reference (`test/`).

Per layer, per lane:

1. `v2c = sat(APP - c2v_old)` over the row's columns
2. track min1, min2, index of min1, sign product
3. `c2v_new = sign · max(min_k - offset, 0)`
4. `APP = sat(v2c + c2v_new)`

## Vectorisation: intra-frame along Z

Each core column's APP is stored once with scratch on either side; the
shifted view `APP[(k + s) mod Z]` of a chunk of 16 (or 32) checks is one
unaligned load, except in the one chunk per edge whose window crosses Z
("straddle"), which blends two loads and stores twice. The last chunk is
masked when Z is not a multiple of the width.

For Z < 16 a whole column fits in one vector: the rotation is a single byte
shuffle (`tbl` on NEON, `pshufb` on x86) and the update is stored back
through the inverse shuffle. Lanes Z..15 idle, but the 5G codes with Z < 16
carry at most 330 bits, so that is cheap: 7-42x the scalar decoder, about
2 us per iteration for BG1 on one x86 core.

Why not inter-frame everywhere: state for one BG1 Z=384 low-rate code block
is ~10 KB APP + ~100 KB compressed c2v; 16 interleaved code blocks is
~1.7 MB, far beyond L1/L2, and it requires 16 equal-size code blocks to be
available at once.

## Memory reductions

- **Degree-1 parity columns:** their v2c is the channel LLR, so they need
  no APP storage and no update; they are read-only, streamed input.
- **Rate-aware row skipping:** only rows whose degree-1 parity column was
  transmitted (after rate matching) are processed.
- **Compressed c2v:** min1, min2, idx, sign bits per check.
- **Target:** the active layer fits in L1 (32 KB D-cache); full decoder
  state fits in L2; channel LLRs prefetched.

## Scheduling

Cortex-A55 is in-order, dual-issue, with two 64-bit SIMD pipes (~one
128-bit integer op per cycle). Throughput therefore depends on unrolling
and interleaving independent dependency chains (several Z-chunks or merged
orthogonal rows per loop body) to cover instruction latencies.

## Early termination

Track whether any hard decision changed during an iteration, plus an
incremental syndrome check over the processed rows; optional CB-CRC check.

## Throughput model

~20 NEON ops per 16 edges per iteration (pass 1 ≈ 13, pass 2 ≈ 7), so
≈ 1.25 cycles/edge/iteration at one op/cycle, ignoring memory stalls.

| Case | Edges | Time/iter @1.8 GHz | Info bits | Mbps |
|---|---|---|---|---|
| BG1 Z=384 R≈1/3 | ~121k | ~84 µs | 8448 | ~20 @5 it |
| BG1 Z=384 R≈0.9 | ~31k | ~21 µs | 8448 | ~80 @5 it, ~130 @3 it |

## Baselines to beat

NEON LDPC decoders in srsRAN Project and OpenAirInterface, measured on the
same core, same Z/rate, both at fixed iterations and at fixed SNR with early
termination.

## Is hand-written assembly worth it on the A55? (2026-12-22)

llvm-mca's Cortex-A55 model on the straight-line fast path of the
degree-4 + degree-1 row kernel (one 16-check chunk):

| Build | Instructions | Cycles | IPC | NEON-pipe bound |
|---|---|---|---|---|
| GCC 15 `-O3 -mcpu=cortex-a55` | 91 | 108 | 0.84 | 69 |
| Clang 21 `-O3 -mcpu=cortex-a55` | 90 | 104 | 0.87 | 68 |
| two chunks interleaved (Clang) | 191 | 231 | 0.83 | 137 |

The model issues about one instruction per cycle, with the 128-bit NEON
work occupying both FP pipes. A hand count of the minimum instruction
sequence for this kernel is about 92, so the compiler is already at the
bound. Interleaving independent chunks to hide latency doesn't help.
Hand-written assembly would gain a few percent at most; the levers are
fewer instructions per edge. To be revisited with measurements on real
A55 hardware (load-use latency and store-buffer effects are outside the
model).
