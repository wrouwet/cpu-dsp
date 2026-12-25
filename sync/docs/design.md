# sync: design notes and measurements

## Method

The metric is llvm-mca (LLVM 21) with `-mcpu=cortex-a55` and
`-mcpu=cortex-a78`. Single loops are measured directly (100 iterations).
End-to-end numbers come from `tools/mca_trace.py`: the static AArch64
benchmark (`bench/bench_sync.c mark <case> <impl>`) runs under
`qemu-aarch64 -cpu cortex-a55` with exec logging streamed through a pipe;
every basic block executed between the two `sync_mark()` calls is charged
its llvm-mca steady-state cost times its execution count. Hot loops are
single blocks, so their cost is llvm-mca's loop throughput; cold code is
costed in isolation (slightly pessimistic for the out-of-order A78). No
caches, no branch prediction. The "A55" column runs the A55 variant, the
"A78" column the A78 variant (the kernel selection the library makes on
that core). GCC 15.2, `-O3 -mcpu=cortex-a55`.

## Headline numbers

LLVM 21's `-mcpu=cortex-a78` scheduling model is inherited from an older
big core (Cortex-A57 class), so every end-to-end number below was also run
with `-mcpu=neoverse-n1` (an A76 derivative, A78-class) as a cross-check:

| Workload (A78 variant) | cortex-a78 model | neoverse-n1 model |
|---|---|---|
| PSS 20 ms, 1.92 Msps | 2.75 M | 2.45 M (A55 variant: 2.42 M) |
| PSS 20 ms, 3.84 Msps | 9.10 M | 8.46 M |
| PSS 20 ms, 7.68 Msps, SDOT / FFT | 33.7 M / 23.0 M | 31.8 M / 14.2 M |
| NR SSS 336 | 33 k | 17 k |
| PRACH L = 839 per antenna | 81 k | 33 k |
| DVB-S2 frame sync + PLSC | 1.16 M | 0.79 M |
| NCO cs16, 30720 samples | 100 k | 74 k |

On the N1 model the PSS kernel's two schedules are equal (24 cycles per
group, the 2-SDOT/cycle bound, for both); the A78-model difference (25 vs
28) is the only evidence for keeping GCC's code on big cores, so the
selection costs nothing either way while the A55 gain (1.7x) is large.

| Workload | A55 cycles | A78 cycles |
|---|---|---|
| NR PSS search, 20 ms at 1.92 Msps (nfft 128, 38400 lags x 3 N_ID2) | 5.70 M (148 / lag) | 2.75 M (72 / lag) |
| same, nseg 4 (CFO-robust) | 6.03 M | 3.15 M |
| NR PSS search, 20 ms at 3.84 Msps (nfft 256) | 19.3 M (252 / lag) | 9.10 M (118 / lag) |
| NR PSS search, 20 ms at 7.68 Msps (nfft 512), SDOT | 71.5 M | 33.7 M |
| same, FFT method (AUTO at nfft >= 512, nseg 1) | 49.5 M | 23.0 M |
| NR SSS, 336 hypotheses (coherent, 1 N_ID2) | 69 k | 33 k |
| NR SSS, 1008 hypotheses | 204 k | 96 k |
| LTE SSS, 336 hypotheses (168 N_ID1 x 2 subframes) | 55 k | 25 k |
| PBCH DMRS, 8 hypotheses (incl. Gold generation) | 54 k | 23 k |
| PRACH L = 839, N_CS 13, 64 preambles, 1 antenna | 112 k | 81 k |
| PRACH L = 139, N_CS 23, 64 preambles (11 roots), 1 antenna | 266 k | 195 k |
| DVB-S2 PL frame sync over a normal QPSK frame with pilots (33282 symbols) + PLSC decode | 3.69 M (111 / symbol) | 1.25 M (38 / symbol) |
| NCO cs16, 30720 samples | 237 k (7.7 / sample) | 100 k |
| NCO cf32, 30720 samples | 210 k (6.8 / sample) | 110 k |
| CP CFO, 14 symbols at nfft 2048 | 1.70 M | 0.68 M |

Real time: a 20 ms PSS search at 1.92 Msps is 5.7 M cycles, 2.9 ms of a
2 GHz A55 (15% of real time); 1.4 ms on an A78 at 2 GHz.

## PSS correlation kernel

A PSS search correlates every lag with three replicas of L = nfft
samples: 3L complex MACs per lag. The input is converted to int8 with one
gain per call (rms 24 per component: clipping at 5.3 sigma, SQNR ~40 dB,
far above the SNR where detection matters) and correlated with SDOT
(int8 dot product, 16 MACs per instruction, both cores have it).

**Lanes are lags.** `SDOT vd.4s, vn.16b, vm.4b[i]` multiplies each 4-byte
group of a 16-byte sample load with one 4-byte group of the replica. A
4-byte group is two complex samples, so lane j of a load at sample n + k
holds samples n + k + 2j, n + k + 2j + 1: exactly what lag n + 2j needs at
taps k, k + 1. A second load at n + 1 + k serves the odd lags. Replica bytes
(pr, pi, pr', pi') give Re x conj(p), (-pi, pr, -pi', pr') give Im. Every
multiply is useful, there are no horizontal reductions, and accumulators
are exact int32 (bit-identical across C, NEON and assembly). Per 8 taps x 8
lags x 3 hypotheses: 8 sample loads, 6 replica loads, 48 SDOTs.

| Kernel, one 8-tap group (192 complex MACs) | A55 | A78 |
|---|---|---|
| bound (SDOT issue) | 48 | 24 |
| GCC 15 from intrinsics (`sync_pss_corr_s8_neon`) | 101 | 25 |
| generated A55 schedule (`sync_pss_corr_s8_a55`) | 51 | 28 |

GCC chains the four SDOTs of an accumulator back to back (SDOT latency 4
on the in-order A55). `tools/gen_pss_a55.py` orders the 48 SDOTs so an
accumulator is touched at most every 4 SDOTs, pairs every load with an
SDOT in the second issue slot after the last read of its register and
>= 3 cycles before its first use (software-pipelining the next group's
loads), and uses register-offset loads: their latency (4) equals SDOT's,
so under the A55's in-order write-back a load can pair behind an SDOT,
where an immediate-offset `ldur` (latency 3) waits a cycle. The last 3
cycles are the pointer and counter updates, which do not pair behind
SDOTs in the model. The A78 runs the generated code at 28 cycles
(register-offset loads cost it) and GCC's at 25, so the two cores keep
different code: end to end (PSS 20 ms, 1.92 Msps) the A55 code on the A78
is 2.99 M cycles vs 2.75 M for GCC's, GCC's code on the A55 9.45 M vs
5.70 M.

Around the kernel: the cs16 -> int8 conversion (NEON), window energies
from int32 prefix sums (vector scan), and a division-free peak search
(m / E > best <=> m > best E, four lags per vector, winners redone in
scalar) brought the non-kernel share from 60% to 30% of the A55 total.

**Segments (nseg).** The replica is split into nseg segments combined
non-coherently: the accumulators are converted and squared at segment
ends, so SDOT work is unchanged (nseg 4: +6% at 1.92 Msps). It keeps
detection under CFO: at 7 kHz CFO, 3 taps, -3 dB, Pd 0.98 with nseg 4 vs
0.60 with nseg 1.

**FFT method.** Overlap-save with N = 4L: one forward FFT per 3L + 1 lags
and 3 nseg inverse FFTs. With the internal FFT (radix 4, NEON, not tuned
like fft/'s will be) it wins only at nfft 512 (49.5 M vs 71.5 M A55);
segments multiply its cost but not SDOT's. AUTO: FFT for nfft >= 512 and
nseg 1, else SDOT. A faster FFT from fft/ moves the crossover down; the
choice is in `choose_method()` (pss.c).

**Rejected / not done.** 16-bit SMLAL / SQRDMLAH (4 or 8 MACs per op, and
16-bit accumulation needs pre-scaling): SDOT is 2-4x denser. Float FMLA:
4 MACs per op, and llvm's A78 model gives FMLA q half SDOT's throughput.
LTE's u = 29/34 replicas are conjugates (one set of four real sums could
serve both), but that saves nothing with SDOT, where real and imaginary
parts are separate dot products anyway.

## SSS: m-sequence correlation by Hadamard transform

An m-sequence b(i) = (-1)^x(i) of degree m satisfies x(i + j) = <L_j, S_i>
with S_i the register state at i and L_j the state-transition row; both
run through all non-zero m-bit vectors, so the 2^m - 1 cyclic
correlations sum_i w(i) b(i + j) are one 2^m-point Walsh-Hadamard
transform of W[S_i] = w(i), read at L_j. NR SSS is a(n + m0) b(n + m1): per
N_ID2, three m0 values, each one 128-point FWHT gives all 112 m1 (336
hypotheses in 3 x 7 x 128 complex adds instead of 336 x 127 MACs). LTE SSS:
the even subcarriers give E(m) in one 32-point FWHT, the odd ones O_j(m) for
the 8 z1 shifts in 8 more, and every (N_ID1, subframe) hypothesis is
|E(m0) + O_{m0 mod 8}(m1)|^2 (or the subframe-5 swap): 9 FWHTs for 336
hypotheses. Both reproduce the brute-force metrics exactly (tests).

Coherent detection uses the PSS REs as channel reference. The raw
per-subcarrier estimate is as noisy as the SSS and made coherent detection
worse than non-coherent below 0 dB (Pd 0.47 at -6 dB); smoothing it over 7
subcarriers gives 0.99 (NR, -6 dB) and 0.98 (LTE, -3 dB) and tolerates
~2 us of delay spread at 15 kHz.

PBCH DMRS: 8 Gold sequences (word-parallel generator, 28 bits per step),
144 REs correlated in groups of 6 and combined non-coherently (groups of
12 lost 3-10 points of Pd under 3 us of delay spread).

## PRACH

Per root, Z = sum_rep Y conj(X_u) (NEON), zero-padded to nifft, one IFFT
(FFT hook) gives the interpolated cyclic correlation; antennas add PDPs.
Preamble v (shift C_v = v N_CS) with delay d peaks at (d - C_v) mod L. The
noise floor is the PDP mean over bins below threshold x mean; the threshold
solves the per-preamble false-alarm target for Gamma(nant) bins over N_CS
independent lags (measured: 1.0e-3 per preamble for a 1e-3 target).
Parabolic interpolation gives 0.12-sample rms delay error (L = 839, AWGN).

## DVB-S2

**Frame sync.** Differentials d(n) = x(n+1) conj(x(n)) remove the CFO
up to a common rotation (tests up to 0.2 Rs). SOF: 25 known terms; PLSC:
the 32 pairs (y_i, y_i ^ b7) give d at even header offsets known up to the
sign b7. Both carry the same phase, so the metric is
max(|cS + cP|, |cS - cP|)^2 = |cS|^2 + |cP|^2 + 2 |Re cS conj cP|,
normalised by 57 times the tap energy. The correlation runs on int8
differentials with SDOT, lanes are lags with byte offsets (four loads at
n + s serve 16 lags per 4 taps); the stride-2 PLSC taps run on the
even/odd decimated planes where they are contiguous: 7.5 SDOTs per lag.
The int8 path detects exactly like the float reference (max metric
difference 0.004).

**PLSC decoding** needs no phase reference: for a CFO hypothesis f,
C = S_f + (-1)^b6 FHT32(v)[w] with v_i = r(26+2i) + (1-2 b7) r(27+2i) and
S_f the SOF correlation; the metric |C|^2 over 128 codewords x a CFO grid
(step 0.003 cycles/symbol) is the ML decision with the SOF added
coherently. The first version estimated phase and CFO from the 26 SOF
symbols and failed 87% of headers at 0 dB with +-2e-3 CFO; the grid
decoder has no errors in 240 headers at -4 dB. The data-aided CFO
refinement on the 90 known symbols reaches 4.6e-4 cycles/symbol rms at
0 dB, the Cramer-Rao bound for 90 symbols.

Gardner TED with cubic Farrow interpolation (MER 24 dB after lock, RC 0.35,
0.37-symbol offset, 2e-5 rate offset). DD-PLL for QPSK..32APSK reaches the
ideal MER from a header/pilot-aided start; started 0.2 rad off with
2e-4 cycles/symbol of CFO, the 32APSK outer ring (pi/16 decision margin)
false-locks, so acquisition belongs to the header and pilot estimators.

## ArmRAL 26.10

ArmRAL has no synchronisation functions; the overlap is the primitives a
PSS search would be built from. Same NR PSS replicas, L = 128, 2048 lags x
3 hypotheses (`bench/armral/armral_vs_sync.c`, traced like the rest; all
find the planted peak):

| Implementation | A55 cycles | A78 cycles | vs sync (A55 / A78) |
|---|---|---|---|
| sync `dsp_sync_pss_correlate` (normalised metric, peaks) | 330 k | 161 k | 1 |
| `armral_cmplx_vecdot_i16_32bit` per lag and hypothesis | 3.12 M | 0.99 M | 9.5x / 6.2x |
| `armral_cmplx_vecdot_f32` per lag and hypothesis | 4.28 M | 1.69 M | 13x / 10x |
| `armral_cmplx_vecdot_i16` (Q15 saturating) | 6.35 M | 1.76 M | 19x / 11x |
| `armral_corr_coeff_i16` (normalised) per lag and hypothesis | 5.54 M | 3.13 M | 17x / 19x |

The ArmRAL loops are the natural use of its API (one call per dot
product); sync's advantage is structural (int8 SDOT with lanes as lags, no
per-lag reductions, all hypotheses per load) more than scheduling.
`armral_corr_coeff_i16` also overflowed (wrong peak) at full 13-bit input
and needed 2 bits of headroom. `armral_cmplx_vecmul_f32` over 839 samples
(PRACH's frequency-domain product): 6.7 k / 2.3 k cycles.

## Kernel selection

See docs/api.md: per-call `sched_getcpu()` + per-CPU MIDR class table
(idempotent atomic fill), A55 variant for Cortex-A53/A55/A510/A520,
A78 variant otherwise; both variants produce identical results, so
migration is safe. Only the PSS correlator has two variants today: it is
the only kernel where the best A55 and A78 codes differ measurably (other
kernels were either within noise between schedules or not worth an
assembly generator yet; the DVB-S2 SDOT correlator is the next candidate:
~1.1 M of its 3.7 M A55 cycles are in-order stalls GCC leaves).

## Accuracy summary (tests, double-precision references)

| Test | Result |
|---|---|
| PSS, 1.6 ms windows, 5% FA threshold, AWGN | Pd -12/-9/-6 dB: 0.15/0.80/1.00, identical int8 / FFT / double |
| PSS, 3-tap, -6 dB | int8 0.90, double 0.88 |
| PSS, CFO 7 kHz, 3-tap, -3 dB, nseg 4 | 0.97-0.98 (nseg 1: 0.60-0.75) |
| PSS fine CFO, +-7 kHz | 566 / 185 / 68 Hz rms at 0 / 10 / 20 dB |
| NR SSS coherent, -6 dB, 4-tap, 336 / 1008 hyp | Pd 0.98 / 0.96; fast == brute force in every trial |
| LTE SSS coherent, -3 dB | Pd 0.97-1.00 (N_ID1 and subframe) |
| PBCH DMRS, 3-tap, -6 / 0 dB | Pd 0.93-0.98 / 1.00 |
| CP CFO, 12 symbols, 0 / 10 / 20 dB | 0.0143 / 0.0033 / 0.0010 SCS rms (double ref 0.0141 / 0.0033 / 0.0010); cs16 = cf32 |
| Delay from DMRS slope, 0 / 20 dB | 0.41 / 0.017 samples rms |
| NCO | cf32 1.9e-7 max relative error over 1e5 samples, phase-continuous across calls; cs16 2.2 LSB max |
| RSRP / noise bias (Rayleigh) | < 0.05 dB |
| PRACH L = 839, -13 dB, 2 antennas | Pd 1.00 (AWGN and 3-tap), FA 1.0e-3 / preamble |
| PLSC decode, -4..0 dB, CFO +-2e-3 | 0 errors / 240 per point |
| PL frame sync, 1 dB, CFO 0.15 Rs | both SOFs found 1.00, int8 = float |
| Pilot-aided CFO, 16 blocks, 0 dB | 8e-7 cycles/symbol rms |
