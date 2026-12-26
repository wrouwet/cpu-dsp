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

### Packed syndrome and CRC stop (2026-12-26)

The byte-wise syndrome costs about 12 cycles per edge and vector on a
Cortex-A55, and near convergence most of it runs in every iteration. For
Z > 64 only the first chunk of each row is now tested that way; if it
passes, the hard decisions are packed to bits and the rest is done as in the
encoder, 128 checks per vector (`src/ldpc_syn.c`). Decisions and iteration
counts are unchanged.

With `cfg.crc_len` set the decoder stops once the four core rows and the
block's CRC check. The extension rows then need not be satisfied: they only
confirm degree-1 parity bits. With 16 or more active rows this is tested
four times per iteration. Testing all rows more often than once per
iteration was tried and does not pay.

i.MX 95, one A55 core at 1.8 GHz, Z = 384, 96 blocks per point, at most 10
iterations, us per block:

| Code, Es/N0 | before | parity stop | CRC stop |
|---|---|---|---|
| BG1 R=1/3, -0.5 dB | 866 | 837 | 767 |
| BG1 R=1/3, 1.5 dB | 493 | 458 | 361 |
| BG1 R=1/2, 1.8 dB | 575 | 555 | 512 |
| BG1 R=8/9, 7.5 dB | 112 | 106 | 107 |
| BG2 R=1/5, -2.8 dB | 512 | 493 | 437 |

Over 36000 blocks at 12 points between BLER 0.5% and 36% the CRC stop lost
no block against the parity stop and passed no wrong one.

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

### Measured on silicon: the model's rules were wrong (2026-12-25)

Timed on an NXP FRDM-IMX95-PRO (6x Cortex-A55, 1.8 GHz, one pinned core,
cycle counter around probe loops of independent instructions). Against
the llvm-mca rules listed above:

- there is no in-order write-back rule: `sqabs` followed by an independent
  `eor` issues in 2 cycles;
- `ldr q` holds the load pipe for two cycles in which no ASIMD op issues;
  `ldr d`, `ldr x` and `ins v.d[1], x` each pair behind an ASIMD op, so a
  16-byte load split into those three costs no ASIMD cycle;
- `str q` never pairs with an ASIMD op, and `stp q` costs as much as two
  `str q`: store pairing gains nothing here;
- `sshr` is a full q-form op; 64-bit `madd` costs about two cycles
  (`smaddl` one);
- accesses not aligned to 8 bytes (`str q`: 16) block issue: `ldr q` 4
  cycles in all, `str q` 2, each half of a split load 1, and one more when
  another access follows in the next cycle.

`a55sched.HwMachine` implements these rules. On 220 random sequences of
independent instructions it predicts the measured cycles exactly for 206,
and for 177 of 220 with unaligned accesses mixed in (sums within 2%).
Cycles per chunk with the shifts of BG1, call overhead excluded:

| Row | llvm-mca schedule | measured-rule schedule |
|---|---|---|
| degree 4 + degree-1 | 114 | 100 |
| degree 8 + degree-1 | 214 | 193 |
| degree 19 | 448 | 433 |

Decoder, 10 fixed iterations, us per code block (GCC 13.3, `bench_ldpc 0.3`):

| Code (Z = 384) | before | after |
|---|---|---|
| BG1 R=1/3 | 1160 | 1083 |
| BG1 R=1/2 | 767 | 725 |
| BG1 R=8/9 | 284 | 276 |
| BG2 R=1/5 | 717 | 654 |
| BG2 R=2/3 | 183 | 171 |

The loop bodies still run about 10-15% above HwMachine's count with real
shifts. The encoder and turbo kernels are still scheduled with the
llvm-mca rules.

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

## Polar decoder (2026-12-22)

CA-SCL with fast-SSCL nodes (rate-0, repetition, rate-1 with up to L-1
flips, SPC with up to L-1 double flips), int16 LLRs. The rework keeps every
decision of the previous decoder: the hash of decoded bits and return codes
over 18 DCI/PBCH/UCI configurations x L = 1, 2, 4, 8, 16, 32 x 300 noisy
frames is identical on x86 (SSE), scalar and AArch64.

- **Flattened schedule.** The node tree is built once per code (cached with
  the construction) into an op list: f, g, combine, special nodes. Paths
  walk it in lock step.
- **No reference counts.** Because all paths rewrite a stage at the same
  time, each path writes the buffer with its own id and keeps, per stage,
  the id of the buffer it reads (LLRs and left-child partial sums). A clone
  copies two 16-byte rows. Node outputs go straight to the parent's
  left-child buffer, or to a per-stage right-child buffer read by the
  parent's combine.
- **No per-path bit arrays.** The decoded bits of a candidate are recovered
  at the end as x G_N of its codeword estimate (the right spine is combined
  only for the candidates whose CRC is checked).
- **Flip rounds on triples.** Rate-1/SPC rounds work on (origin, flip set,
  metric); path state is touched once per node. With a full list a flip
  whose lower bound already exceeds every unflipped metric is rejected
  without finding its position, and a round with no possible flip ends the
  node: later candidates are never smaller and ties keep the same order.
- **Selection.** Metrics stay below 2^25 (N |LLR| <= 1024 x 32767), so value
  and index pack into one distinct int32 key. L = 8 and 4: column sort,
  transpose and two 4+4 merges; the L smallest are min(A[i], B[L-1-i]) of
  the two sorted halves, the threshold their maximum. L = 2: ranks from 6
  compares.
- **L = 1** has its own loop: buffers resolved per op at schedule time, no
  metric (one path never compares), repetition = sign of the sum, and a
  frozen left child skips its f entirely (g with u = 0 is a saturating add).
- **Rate recovery** sums repetitions in N-wide passes (at most 256 int8
  values, so int16 never overflows and one final clamp equals per-step
  saturation) and applies the sub-block interleaver as 32 block copies.

Cortex-A55 estimate: `tools/polar_a55.py` runs `tools/polar_trace.c` (one
decode of the bench_polar inputs) under `qemu-aarch64 -cpu cortex-a55
-one-insn-per-tb`, takes the dynamic instruction stream between two marker
calls and feeds it to `llvm-mca -mcpu=cortex-a55` as straight-line code. It
ignores branch mispredictions and cache misses (a lower bound), and models
calls as their link-register write (llvm-mca would charge 100 cycles each).
Cycles per block, original decoder (5f0ee7b) -> now:

| Case | L=1 | L=2 | L=4 | L=8 |
|---|---|---|---|---|
| PBCH (K=56, N=512) | 73.6k -> 12.9k | 104k -> 36.1k | 175k -> 56.8k | 336k -> 98.3k |
| DCI A=40, E=216 (N=256) | 35.3k -> 9.0k | 61.5k -> 27.4k | 129k -> 45.0k | 291k -> 81.8k |
| DCI A=60, E=864 (N=512) | 83.7k -> 15.5k | | | 468k -> 134k |
| UCI A=20, E=100 (PC bits) | 22.1k -> 7.4k | | | 140k -> 43.2k |
| UCI A=100, E=300 | 67.0k -> 19.5k | | | 466k -> 135k |
| UCI A=500, E=1200 (2 x N=1024) | 265k -> 76.2k | | | 1801k -> 532k |

Those decodes reuse the cached construction. When the code changes
(blind decoding over sizes) the construction and op list are rebuilt:
DCI A=40 E=216 57k -> 25k cycles at L=1 and 313k -> 95k at L=8, UCI A=100
E=300 95k -> 44k and 493k -> 154k. The op list is built from frozen and
information bit masks, typing only visited nodes by popcounts over their
range (same types as the bottom-up rules; checked on 9744 codes).

Encoding (construction included, as the encoders run it on every call;
info set from per-N reliability sequences in src/polar_qn.h, SIMD x G_N,
block-copy rate matching): PBCH 78.1k -> 12.8k, DCI A=40 E=216 40.8k ->
10.8k, DCI A=60 E=864 79.4k -> 14.2k, UCI A=20 E=100 27.0k -> 8.1k, UCI
A=100 E=300 68.7k -> 18.7k, UCI A=500 E=1200 209k -> 56.9k.

Kernel costs (llvm-mca, A55, one call): f 8 lanes 16 cycles, g 8 lanes 20,
combine 16 bytes 5, hard decisions 16 lanes 13, least-reliable search 16
positions 59 (64: 171), L = 8 selection of 16 candidates 134 cycles / 79
instructions. Before, a list step averaged about 1030 instructions
(insertion sort, kills, clones with reference counting and bit-array
copies) and a least-reliable search about 300.

Where L = 8 time goes now (DCI A=40): flip rounds of rate-1/SPC nodes
about 45%, f/g/combine about 30%, repetition nodes 10%. The rounds are
sequential (each prunes the list) and branchy; that is the next target.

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

## Cortex-A78 as a second target (2026-12-24)

The A78 is out of order, decodes four instructions per cycle and has two
128-bit NEON pipes. The A55 kernels were scheduled for in-order
write-back; the question was where A78-specific code pays, and how to
choose it per call on big.LITTLE systems.

### The model

`llvm-mca -mcpu=cortex-a78` in LLVM 21 has no A78 model: it schedules
with the **Cortex-A57** model (3-wide dispatch, one load and one store
pipe, a 128-bit store as 3 uops and two store-pipe cycles, BSL and TBL as
multi-uop). That is the metric used here, but it overstates the cost of
uops and stores on a real A78. `-mcpu=neoverse-n1` (the A76-derived
server core, the A78's closest relative with a model) is reported as a
second opinion; a change was kept only if it helps the A78 metric and
does not hurt the N1 model (nor, for shared kernels, the A55 model).
Tools: `tools/mca_loops.py` (steady-state cycles of every loop in an
assembly file, for several cores) and `tools/mca_trace.py` with
`tools/fec_trace.c` (one library call, executed instruction stream under
qemu, as `tools/a55_trace.py`).

### Findings

- **The A55 kernels are near the A78 bound.** Every hot loop is
  throughput-bound on the A78 models, not latency-bound: the LDPC row
  kernels by dispatch (A57 model) or the NEON pipes (N1 model), the turbo
  backward recursion by the NEON pipes, the turbo forward recursion by
  stores. Interleaving two chunks, rows or code blocks exposes latency
  the out-of-order core already hides; it adds registers and changes
  nothing in either model (tried on the LDPC row kernel: identical
  cycles for every schedule tried, which is also why the A78 kernels are
  not annealed).
- **Compiler tuning does not matter.** The whole library compiled with
  `-mcpu=cortex-a78` instead of `cortex-a55` moves the A78-model cycles
  of every traced case by less than 1% (LDPC, turbo, polar, DVB, CRC,
  rate matching). One build serves both (`CPUFEC_ARM_CPU` exists for
  experiments).
- **Stores are the lever.** Merging adjacent 128-bit stores into `STP Q`
  costs nothing on the A55 model (an STP Q takes one STR Q's store slot)
  and saves uops and store-pipe or NEON-pipe cycles on both A78-class
  models. `a55sched.pair_stores` does this after scheduling, in every
  generator (`tools/pair_stores.py` upgraded the committed files):
  turbo forward int16 175 -> 153 A78 cycles per 8 steps (N1 176 -> 151),
  LDPC encoder accumulation 3 vectors 17 -> 15 per edge, unpack 26 -> 23
  per 128 bytes, LDPC row kernels 0-6%; A55 cycles unchanged or lower in
  every kernel. These kernels stay single (good on both).
- **LDPC row kernels: a second variant.** `GEN_TARGET=a78
  tools/gen_ldpc_a55.py` emits `ldpc_a78_<D>_<G>` with the same interface
  and arithmetic: column stores as `ST1` through an address register (one
  NEON store-data op in the N1 model, against two for `STR Q` at a
  register offset), no pointer copies for the software pipeline (renaming
  makes them pointless), paired c2v stores, and the schedule with the
  fewest A78-model cycles among those tried. It is 10-25% slower on the
  A55 model (ST1's write-back latency), so it needs run-time selection.
  D = 19 runs out of GPRs for ST1 and falls back to `STR`.

Cycles per 16-check chunk, steady state (`tools/mca_loops.py`), the A55
kernel at c0451b5 against the kernel each core now runs (A55 column
includes the degree-1 fix of b6f06f2, +3-5 cycles on rows with a
degree-1 edge):

| Row (D + degree-1) | A55 c0451b5 | A55 now | A78 c0451b5 | A78 now | N1 c0451b5 | N1 now |
|---|---|---|---|---|---|---|
| 3 + 0 | 44 | 44 | 32.1 | 28.1 | 26.0 | 23.5 |
| 4 + 1 | 64 | 67 | 48.0 | 43.1 | 40.5 | 38.5 |
| 6 + 0 | 77 | 77 | 60.1 | 52.1 | 50.0 | 45.0 |
| 8 + 1 | 121 | 125 | 88.1 | 78.1 | 77.0 | 68.0 |
| 10 + 0 | 135 | 135 | 100.1 | 88.1 | 87.0 | 77.0 |
| 19 + 0 | 266 | 266 | 184.1 | 180.1 | 165.1 | 160.1 |

End to end (one decode iteration, `tools/mca_trace.py`; the A55 column
runs the A55 kernels, the A78 and N1 columns the A78 kernels):

| Case | A55 c0451b5 -> now | A78 c0451b5 -> now | N1 c0451b5 -> now |
|---|---|---|---|
| BG1 Z=384 R=1/3 | 149443 -> 152884 (+2.3%, degree-1 fix) | 88429 -> 83377 (-5.7%) | 73582 -> 70452 |
| BG1 Z=384 R=8/9 | 43574 -> 43681 | 24108 -> 23730 | 20242 -> 19783 |
| BG2 Z=384 R=1/5 | 95554 -> 98387 (+3.0%, degree-1 fix) | 56068 -> 52984 (-5.5%) | 46093 -> 44351 |
| BG2 Z=52 R=1/3 | 15695 -> 15914 | 7243 -> 6953 (-4.0%) | 5303 -> 5048 |
| DVB-S2 short 1/2 | 166487 -> 166545 | 60834 -> 58448 (-3.9%) | 43249 -> 41617 |
| LTE turbo K=6144, int16 | 214109 -> 214118 | 113716 -> 109456 (-3.7%) | 103976 -> 98422 |
| LTE turbo K=6144, int8 | 141285 -> 141296 | 73977 -> 73329 | 69063 -> 66179 |

Without the degree-1 fix the A55 rows are unchanged (the A55 kernels
only gained store pairing).

### Shared C improvements found on the way

Both cores gain; the traces showed scalar code that dominated its call.

| Case (cycles per call) | A55 c0451b5 -> now | A78 c0451b5 -> now |
|---|---|---|
| LDPC rate matching BG1 Z=384, E=25344, Qm=4 | 202955 -> 51606 | 50782 -> 15749 |
| LTE turbo encoder K=6144 (vectorised QPP index) | 117102 -> 72840 | 52348 -> 31562 |
| LDPC encoder BG1 Z=384, bit per byte | 19628 -> 19532 | 12192 -> 11254 |
| LDPC encoder BG1 Z=384, packed | 13493 -> 13493 | 7226 -> 6700 |

Kernels checked and left alone (already at the A78 bound, or no A78
gain in either model): polar decoder and encoder (C, 3x fewer cycles on
the A78 than on the A55 already), CRC and bit packing, small-block UCI
codes, DVB BCH and bit interleaver, LDPC rate recovery (the per-row LD4
loop beat a row-interleaved version: 49.6k vs 79.6k A55 cycles).

### Choosing per call

Options measured or estimated:

| Mechanism | Cost per call | Notes |
|---|---|---|
| `MRS MIDR_EL1` each call | one trap: Linux emulates the read for EL0 (exception entry, decode, return), roughly 0.5-2 us | estimate; no Arm hardware here. Too much for small decodes. |
| `sched_getcpu()` + per-CPU table from sysfs | about 50 instructions: 91 cycles A55 model, 32 A78 (cold, straight line) | glibc >= 2.35 reads the rseq area, no system call |
| homogeneous system: cached constant | about 20 instructions: 33 / 17 cycles | the usual case |
| caller hint per thread | a TLS load | for threads pinned to one cluster |

Implemented (`src/core.c`): a thread-local hint (`nr5g_set_core`, public
and optional) first; otherwise the per-CPU table read once from
`/sys/devices/system/cpu/cpu*/regs/identification/midr_el1`; if all CPUs
are one kind, a constant; on big.LITTLE `sched_getcpu()` per call;
without sysfs, one `MRS MIDR_EL1` at start-up and the system treated as
homogeneous. In-order cores (A53, A55, A510, A520, Kryo Silver) get the
A55 kernels, everything else the A78 kernels. The choice is made once
per decode (LDPC and DVB decoders), so even the big.LITTLE path is
below 0.1% of a Z=384 decode and below 1% of the smallest. A migration
during a call costs speed only: all kernels are bit-exact to the scalar
model. `CPUFEC_CORE=little|big` (environment) forces a family for
tests; ctest runs `test_ldpc`, `test_dvb` and `test_vectors` with each.
