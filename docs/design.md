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

Each core column's APP is stored once, followed by a mirror of its first
16 (or 32) bytes; the shifted view `APP[(k + s) mod Z]` of a chunk of 16
(or 32) checks is then always one unaligned load and one store, and an
edge's pointer steps back by Z after the chunk whose window reached the
end. Lanes below min(s, (s - Z) mod W) of the head were written through the
mirror; one merge per edge after the row makes the two copies agree again.
Rows with a repeated column (DVB weight-2 circulants) read the APP as left
by earlier edges, so they use a kernel that blends the two ends of the
column in the window crossing Z ("straddle") instead. The last chunk is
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

After each iteration a full syndrome pass over the stored hard decisions,
stopping at the first failing 16-check chunk, so an iteration that fails
costs about one chunk of one row. (An earlier version also computed each
row's parity inside the kernel as a pre-filter: one vector op per edge on
every iteration, for no decoding benefit.)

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

### Update: yes, with a scheduler that knows the model (2026-12-22)

The conclusion above was wrong in one respect: the compiled kernel is not
at the instruction bound but at about 1.5x it, because llvm-mca's A55 model
has rules the compilers' schedulers don't see. Measured with small probes
and reproduced cycle for cycle by `tools/gen_ldpc_a55.py`'s simulator:

- register writes retire in program order: an op cannot issue until it
  would write back no earlier than the op before it (after `sqabs` or `bsl`,
  latency 4, an `eor`, latency 1, waits three cycles);
- one q-form ASIMD op per cycle, held on one FP pipe for two cycles, and
  only in the first issue slot: an ASIMD op never pairs behind a load,
  store or ALU op; immediate shifts (`sshr`) count as half an op;
- one load and one store per cycle; `ldp q` costs six load cycles,
  post-indexed loads write the base back at once (so they stall after a
  long-latency op).

The generated kernels remove the per-edge branches (column mirrors instead
of straddle selects), drop the per-row parity, fold sign(S) into the two
magnitudes, software-pipeline the chunk loop (chunk k+1 is loaded and
reduced while chunk k is finished) and place every instruction by list
scheduling plus simulated annealing against that model. Cycles per chunk:

| Row | fca11f0 clang | fca11f0 gcc | generated |
|---|---|---|---|
| degree 4 + degree-1 | 131 | 143 | 64 |
| degree 8 + degree-1 | 237 | 257 | 121 |
| degree 19 | 667 | 611 | 266 |

The q-form op count of the degree 4 + 1 chunk is 63 (6 of them shifts), so
about 60 cycles is the floor of this arithmetic. Whether real silicon
honours the in-order write-back rule as strictly as the model is the open
question for the hardware.

## CRC, bit packing and small-block codes (2026-12-22)

CRC: leading zero bits don't change a zero-initialised CRC, so inputs are
padded at the front (to bytes for the table path, to 128-bit blocks for
the carry-less multiply path) and no bit-serial step is left. With PMULL
(probed with `getauxval(AT_HWCAP) & HWCAP_PMULL`) or PCLMULQDQ the message
is folded 128 bits at a time, reduced to 64 bits and Barrett-reduced.
Bit-per-byte input is packed in registers (USHL + ADDP tree) and folded
bit-reflected, which removes the byte reversal from the loop. Without
carry-less multiply: slicing-by-8. All tables and constants are const
(`tools/gen_crc_tables.py`), so there is no lazy initialisation.

Small-block (32, K) decoding: column 0 of Table 5.3.3.3-1 is all ones and
columns 1..5 are the bits of a label that takes every value 0..31 once, so
all 2^K correlations are 2^(K-6) 32-point fast Hadamard transforms (NEON:
8 masks per vector, int16 when sum |L| <= 32767). The decision is the
first maximum in the exhaustive search's order, so outputs are identical,
ties included (`test/test_misc.c` checks against exhaustive correlation on
tie-prone LLRs).

llvm-mca, Cortex-A55, hot loops (loads interleaved by hand where the
compiler's schedule misses the model's in-order write-back rule):

| Kernel | 5f0ee7b | now |
|---|---|---|
| CRC, bit per byte, PMULL | 2.19 cycles/bit (pack + byte table) | 0.15 (19 per 128 bits) |
| CRC, bit per byte, tables | 2.19 | 0.51 (pack + slicing-by-8) |
| CRC, packed, PMULL | 16 cycles/byte | 0.42 (27 per 64 bytes, 4 chains) |
| CRC, packed, tables | 16 | 3.0 |
| pack | 1.19 cycles/bit | 0.13 (17 per 128 bits) |
| unpack | 14 cycles/bit | 0.22 (28 per 128 bits) |
| (32, 11) ML decode | ~110k cycles (2048 x 54) | ~1.5k (4 x 362 + scan) |
| (32, 6) ML decode | ~3.5k (64 x 54) | ~0.2k (one in-register FHT) |

The packed CRC loop is bound by its 8 PMULL (2 cycles each in the model).
x86 (test host, on battery, indicative): CRC 24-44x on 1-8 kbit inputs,
pack/unpack 37-53x, (32, K) decode 1.9-10x, encode 3-9x.
