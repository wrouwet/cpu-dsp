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

## Encoders on the A55 (2026-12-23)

Both 5G LDPC encoders run one packed-bit core. For Z <= 64 each column is
a 64-bit word (rot = one shift of the doubled column for Z <= 32), and
rows are running sums over a flat edge list, so the loop has no row
structure. For Z > 64 a column is its periodic bit extension, a circulant
product is a byte-offset window shifted by s % 8, and the accumulation
loop is generated (`tools/gen_enc_a55.py`, same scheduler as the decoder
kernels): 11/15/19 model cycles per edge for 1/2/3 vectors against
29/32/40 for GCC's loop. The bit-per-byte encoder packs, runs the core and
unpacks (Z > 64 is always a multiple of 8). DVB LDPC encoding uses the same
kernel in quasi-cyclic form (Z = 360), the accumulator as a prefix over
rows plus one bit prefix, and a byte transpose for the output order. DVB
BCH is a 16-bit-per-step table LFSR, with PMULL folding of 32-byte blocks
first when the CPU has it.

End-to-end estimates come from `tools/a55_trace.py`: the executed
instruction stream of one call (qemu exec log) fed to llvm-mca
-mcpu=cortex-a55 (no caches, no branch prediction). Cycles per block,
before (5f0ee7b) and after:

| Case | bit-per-byte | packed |
|---|---|---|
| BG1 Z=384 | 78099 -> 19603 | 22963 -> 13455 |
| BG1 Z=104 | 29358 -> 10634 | 19186 -> 9505 |
| BG1 Z=15 | 15252 -> 6408 | 24005 -> 5060 |
| BG2 Z=384 | 53392 -> 13122 | 15295 -> 9130 |
| BG2 Z=72 | 16466 -> 6715 | 12994 -> 6517 |

| DVB-S2 1/2, N = 64800 | before | after |
|---|---|---|
| BCH encode | 591001 | 12533 |
| BCH decode, no errors | 582388 | 12609 |
| LDPC encode | 2732645 | 39999 |
| bit interleave (3 columns) | 1188037 | 15040 |
| LLR deinterleave (3 columns) | 1058438 | 20487 |
