# libdsp_ofdm design notes

## Gold sequence

c(n) = x1(n + 1600) ^ x2(n + 1600) with two length-31 m-sequences. The
straightforward generator does 1 bit per step; ArmRAL does 64 bits per
step with three PMULLs per m-sequence (carry-less multiplications by the
recurrence). Here both m-sequences are kept as a 512-bit window and
advanced with a power of their characteristic polynomial:

    p1 = D^31 + D^3 + 1              p1^16 = D^496 + D^48 + 1
    p2 = D^31 + D^3 + D^2 + D + 1    p2^16 = D^496 + D^48 + D^32 + D^16 + 1

(squaring a GF(2) polynomial spreads its terms: p(D)^2 = p(D^2)). The
recurrences x1(m) = x1(m-448) ^ x1(m-496) and x2(m) = x2(m-448) ^
x2(m-464) ^ x2(m-480) ^ x2(m-496) have byte-aligned lags of more than 384
bits, so a new 128-bit block is

    x1' = EXT(A1, B1, #8) ^ EXT(A1, B1, #2)
    x2' = (EXT(A2, B2, #8) ^ EXT(A2, B2, #6)) ^ (EXT(A2, B2, #4) ^ EXT(A2, B2, #2))
    c   = A1 ^ A2

of the two oldest window blocks A, B: 11 NEON instructions per 128 bits,
and four consecutive blocks are independent (a block depends on blocks
four and three back). The first version used p^8 (lags 224..248, a
256-bit window): the same instruction count, but every block depended on
the previous one and the in-order A55 waited on EXT latency; p^16 removed
that.

Start: the window at n = 1600 is x1 (a constant table) and x2, which is
linear in c_init: 8 table lookups (one per c_init nibble) give 128 bits,
the scalar p^4 recurrence (EXTR on 64-bit words, lags 112..124) extends
them to 512. An offset s is a polynomial jump: a(D) = D^s mod p(D) by
square-and-multiply on 31-bit polynomials (squaring = bit spreading,
reduction by the sparse p), then x(1600+s+i) = sum_k a_k x(1600+k+i), a
XOR of shifted copies of the window. This is the matrix jump M^s in
polynomial form and costs about 1.7k cycles for any offset up to 2^64;
offsets below 4096 are reached by running the generator instead.

Consumers are fused per 128-bit block: packed bytes (RBIT), bit-per-byte
or masks (TBL replicates two bytes over 16 lanes, CMTST tests one bit per
lane), bit scrambling (EOR, AND), LLR descrambling ((llr ^ m) - m with
m = 0/-1), QPSK reference signals (DUP + CMTST + BSL per 4 floats or 8
int16).

## Cortex-A55 scheduling

llvm-mca's A55 model (and cpu-fec's tools/a55sched.py, which reproduces
it) retires register writes in program order: an EOR (latency 1) behind
an EXT, TBL or FMUL (latency 4) waits three cycles. GCC's A55 scheduler
does not know this, so compiled NEON loops run at 1.5-2x their
instruction count on the in-order core. The Gold loops are therefore
also generated as assembly (tools/gen_gold_a55.py -> src/gold_a55.S) with
that scheduler; see the tables in the README for the effect.

## Resource-grid mapping

The plan classifies every RE of the allocation and compresses each
symbol into RUN / ALT / PER segments (see grid.c). With 273 PRB and DM-RS
type 1 a slot has about 14 segments per layer: one RUN per data symbol and
one ALT per DM-RS symbol. Execution is pure data movement with
single-register LDR/STR Q (glibc's memcpy uses LDP/STP Q, which the A55
issues as 6 load cycles), ST2/LD2 on 64-bit (cf32) or 32-bit (cs16)
elements for the alternating DM-RS type 1 pattern, and 16/32-byte
register copies for the type 2 periods. Reserved REs and PT-RS split
segments locally. The data stream is contiguous per layer in mapping
order, which is the order the equaliser and the demodulator use.

## Precoding

Separate per-layer and per-port buffers, interleaved complex samples.
For w = a + jb, w x = a x + b xs with xs = (-i0, r0, -i1, r1) =
REV64(x) with the real lanes negated. cf32: two FMLA by element per
(port, layer) and 2 REs; xs costs REV64 + EOR per layer vector and is
shared by all ports of a pass (up to 4 ports per pass). The first
version used LD2/ST2 to split re/im; both llvm-mca models charge those
to the FP pipes (the A78 model 4 FP cycles per LD2 .4s), which made it
2x slower. cs16: SQRDMLAH by element for a and by vector for
B = (-b, b, ...) on REV32(x) (one prep op per layer), Q15 with one
rounding per term; the scalar build reproduces it bit-exactly.

At 4x4 cf32 the kernel needs 16 FMLA per RE; LLVM's cortex-a78 model
issues one q-form FMLA per cycle (it uses the Cortex-A57-class model),
so 18 cycles per RE is at that model's bound. A real A78 has two 128-bit
FMA pipes, so expect about half on hardware.

## A55 vs A78

Kernels with two builds: precode (`-mtune=cortex-a55` and
`-mtune=cortex-a78`). Measured in both models:

| Kernel | A55 build on A55 | A78 build on A55 | A55 build on A78 | A78 build on A78 |
|---|---|---|---|---|
| precode cf32 4x4 | 24.2 | 24.7 | 18.1 | 18.1 |
| precode cf32 1x2 | 8.4 | 9.1 | 4.0 | 4.0 |
| precode cs16 4x4 | 13.4 | 12.2 | 5.6 | 5.6 |

cf32 uses the per-core choice (the A55 build is 3-8% faster on the A55);
for cs16 the A78 build wins on both and is used everywhere. The Gold
kernels use the generated A55 assembly on A55 cores (LLR descrambling
0.41 vs 0.69 cycles per LLR, words 0.13 vs 0.15 per bit, including call
and start) and the compiled intrinsics (p^16 window, the same instruction
count) on out-of-order cores, where the in-order write-back rule does not
apply and the compiled code is at the NEON-throughput bound.

## Not done (yet)

- DM-RS position tables (38.211 7.4.1.1.2-3/4, 6.4.1.1.3-3/4): the stack
  passes a symbol mask. The tables in the .docx are partly equation
  images; a generator needs hand-checked fallbacks.
- CSI-RS RE locations (Table 7.4.1.5.3-1): pass them as reserved REs;
  the sequence is `dsp_seq_qpsk_cf32` with `dsp_seq_cinit_csirs`.
- Windowing / time-domain filtering: left to the filter library.
- Low-PAPR type 2 (pi/2-BPSK) sequences, LTE PUSCH DM-RS group/sequence
  hopping and cyclic-shift hopping formulas (the base sequences are here).
- DVB-T2.
