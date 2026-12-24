# Performance

## Method

`tools/filt_mca.py` runs one library call between two `marker()` calls
(`tools/filt_trace.c`, after a warm-up call so the filters are in steady
state) under `qemu-aarch64` with one instruction per translation block,
keeps the executed instruction stream and feeds it to `llvm-mca` (LLVM
21.1) as one straight-line block: end-to-end cycles of the whole call,
including driver code, copies and tails, without caches or branch
prediction. `tools/run_mca.sh` produces the table below; the ArmRAL rows
come from `bench/armral_filt.c` (ArmRAL 26.10 NEON build, same method,
same inputs).

Three CPU models are listed. `-mcpu=cortex-a78` is the requested metric,
but LLVM 21 schedules the Cortex-A78 with its Cortex-A57 model (one q-form
FP op per cycle), so for NEON-bound loops it reports about half the A78's
real FP throughput. `neoverse-n1` (a Cortex-A76-class core with two
128-bit pipes, like the A78) is given as the closer proxy. Numbers are
model cycles, not measurements on silicon; `bench/bench_filter.c` and
`bench/armral_filt speed` measure wall-clock time on a native core.

## FIR (cycles per output sample per tap, 1024 outputs per call)

| Kernel | Taps | A55 | A78 model | N1 model | ArmRAL A55 | ArmRAL A78 | ArmRAL N1 |
|---|---|---|---|---|---|---|---|
| cf32, real taps | 16 | 0.92 | 0.59 | 0.39 | - | - | - |
| cf32, real taps | 32 | 0.75 | 0.55 | 0.33 | - | - | - |
| cf32, real taps | 64 | 0.67 | 0.53 | 0.29 | - | - | - |
| cf32, complex taps | 16 | 1.60 | 1.20 | 0.65 | 3.52 | 1.63 | 1.32 |
| cf32, complex taps | 32 | 1.37 | 1.13 | 0.59 | 3.26 | 1.76 | 1.62 |
| cf32, complex taps | 64 | 1.26 | 1.09 | 0.56 | 3.13 | 1.88 | 1.81 |
| cs16, real Q15 taps | 16 | 0.88 | 0.53 | 0.52 | 1.83* | 1.04* | 1.03* |
| cs16, real Q15 taps | 32 | 0.77 | 0.52 | 0.51 | 1.67* | 1.02* | 1.01* |
| cs16, real Q15 taps | 64 | 0.69 | 0.51 | 0.51 | 1.59* | 1.01* | 1.01* |

Complex-tap rows: 256 outputs per call for both libraries. ArmRAL has
only complex taps (`armral_fir_filter_cf32`); `*` ArmRAL's cs16 FIR
(`armral_fir_filter_cs16`) takes complex taps, four times the multiplies
of real taps, so those rows compare different work. The lower bound is
0.5 (real taps) and 1.0 (complex taps) FMLA per output and tap for one
pipe, half that for two.

## Resamplers (cycles per output sample, cf32, ~1536 outputs per call)

| Ratio | Stages | A55 | A78 model | N1 model |
|---|---|---|---|---|
| ÷2 | HB1 | 25.2 | 17.0 | 10.2 |
| ÷4 | HB2 HB1 | 50.0 | 33.1 | 19.2 |
| ÷8 | HB3 HB2 HB1 | 105.6 | 62.4 | 36.0 |
| ÷16 | HB4 .. HB1 | 199.8 | 113.5 | 65.9 |
| ×2 | HB1 | 11.3 | 7.6 | 4.6 |
| ×4 | HB1 HB2 | 10.6 | 6.3 | 4.0 |
| ×8 | HB1 HB2 HB3 | 10.8 | 5.4 | 3.6 |
| 3/4 (30.72 -> 23.04) | R | 34.1 | 18.1 | 9.9 |
| 4/3 (23.04 -> 30.72) | R | 29.1 | 15.4 | 8.4 |
| 2/3 (23.04 -> 15.36) | R | 39.4 | 20.8 | 11.3 |
| 3/2 (15.36 -> 23.04) | R | 27.5 | 14.7 | 8.0 |
| 4/5 | R | 33.4 | 17.6 | 9.6 |
| 5/4 | R | 28.8 | 15.2 | 8.3 |
| 3/32 (245.76 -> 23.04) | HB3 HB2 HB1 R | 177.7 | 102.3 | 58.6 |

Per output of the decimators, i.e. per 2^k inputs: ÷16 is 12.5 A55 cycles
per input sample. ArmRAL's only resampler is a plain decimate-by-2 FIR
(`armral_fir_filter_cf32_decimate_2`, no half-band zero skipping): with
the 48 taps of a comparable filter, 512 outputs, it takes 143.7 / 85.3 /
79.5 cycles per output (A55 / A78 / N1) against 25.7 / 17.2 / 10.3 for
the 47-tap half-band here (5.6x on the A55); its cs16 variant 140.2 /
48.2 / 80.9 against 39.8 / 22.3 / 13.4 (the cs16 path here runs the float
kernels between conversions).

## RRC pulse shaping (cycles per output sample; RX_DECIM per symbol)

| Roll-off | sps | Taps | TX | RX (rate kept) | RX_DECIM |
|---|---|---|---|---|---|
| 0.35 | 2 | 37 | 26.4 / 14.0 / 7.7 | 31.2 / 20.6 / 11.5 | 48.5 / 25.4 / 13.8 |
| 0.35 | 4 | 73 | 25.8 / 13.7 / 7.5 | 48.6 / 38.5 / 20.6 | 85.4 / 45.4 / 24.5 |
| 0.20 | 2 | 57 | 36.4 / 19.4 / 10.5 | 39.4 / 30.5 / 16.5 | 68.5 / 36.2 / 19.5 |
| 0.20 | 4 | 113 | 35.8 / 19.1 / 10.3 | 71.7 / 58.7 / 30.7 | 125.9 / 68.1 / 36.0 |
| 0.05 | 2 | 145 | 80.7 / 42.9 / 23.0 | 90.1 / 74.8 / 38.8 | 158.8 / 86.6 / 45.4 |
| 0.05 | 4 | 289 | 79.9 / 42.5 / 22.8 | 173.2 / 147.4 / 75.2 | 306.6 / 170.0 / 87.6 |

(A55 / A78 model / N1 model.)

## O-RAN fronthaul (cycles per PRB, 32 PRBs per call)

| Method | w | Compress A55 / A78 / N1 | ArmRAL | Decompress A55 / A78 / N1 | ArmRAL |
|---|---|---|---|---|---|
| BFP | 8 | 24.0 / 13.4 / 8.9 | 40.7 / 16.1 / 11.4 | 20.2 / 11.4 / 6.7 | 27.1 / 13.3 / 7.8 |
| BFP | 9 | 41.1 / 20.4 / 18.8 | 60.5 / 26.4 / 21.1 | 28.0 / 18.6 / 8.2 | 45.4 / 19.4 / 13.9 |
| BFP | 12 | 45.9 / 28.8 / 21.9 | 51.7 / 35.0 / 17.7 | 32.4 / 24.3 / 14.0 | 37.5 / 20.6 / 9.2 |
| BFP | 14 | 55.0 / 33.6 / 26.8 | 57.3 / 39.4 / 19.6 | 43.3 / 25.7 / 18.5 | 63.4 / 27.0 / 21.1 |
| BFP | 16 | 23.4 / 12.8 / 9.2 | - | 22.4 / 11.7 / 5.9 | - |
| mu-law | 8 | 57.8 / 36.8 / 27.8 | 88.1 / 42.1 / 30.0 | 65.7 / 32.5 / 28.4 | 80.5 / 39.7 / 31.3 |
| mu-law | 9 | 77.0 / 43.3 / 37.5 | 117.5 / 53.7 / 42.1 | 77.9 / 41.1 / 31.4 | 101.1 / 47.7 / 39.1 |
| mu-law | 12 | 91.9 / 51.1 / 46.8 | - | 93.3 / 51.3 / 37.3 | - |
| mu-law | 14 | 101.0 / 55.6 / 52.3 | 123.3 / 66.3 / 40.0 | 103.3 / 55.7 / 42.4 | 105.7 / 58.9 / 39.3 |

ArmRAL columns: same model order. On the A55 every row is faster than
ArmRAL (1.04x for 14-bit BFP compression up to 1.7x for 8-bit
compression); under the N1 model ArmRAL is faster for 12/14-bit BFP and
14-bit mu-law (its 14-bit packing uses single-register TBLs and BSL where
this library uses three-register TBLs, which N1 charges more for). The
compressed bytes are identical (`armral_filt check`).

## Conversion and corrections (cycles per complex sample, 1024 per call)

| Function | A55 | A78 model | N1 model |
|---|---|---|---|
| cs16 -> cf32 (Q15 scale, SCVTF #15) | 3.85 | 1.54 | 0.90 |
| cs16 -> cf32 (any scale) | 5.42 | 2.56 | 1.78 |
| cf32 -> cs16 | 6.14 | 2.06 | 1.29 |
| cs16 -> 12-bit packed | 2.77 | 1.78 | 1.19 |
| 12-bit packed -> cs16 | 1.88 | 1.07 | 0.64 |
| DC removal cf32 / cs16 | 7.14 / 4.53 | 2.94 / 1.71 | 1.28 / 1.00 |
| IQ correction cf32 / cs16 | 8.30 / 4.45 | 2.10 / 1.38 | 1.31 / 1.22 |
| power + peak cf32 / cs16 | 4.91 / 4.70 | 1.93 / 1.44 | 0.72 / 1.12 |

These loops are short and not software pipelined; on the A55 their stores
(two cycles per 128-bit store in the model) and the latency of
load -> convert -> store chains dominate. They are cheap next to the
filters but are the next candidates for A55 scheduling.

## What was built, tried and rejected

- **FIR core.** By-element FMLA, 16 outputs in 8 accumulators, tap-major
  so no FMLA waits for its predecessor; windows loaded unaligned (18 per 4
  taps x 16 outputs, under the load-port limit on both cores). GCC's
  schedule of the intrinsics bunched the loads and fused pairs into LDP Q
  (6 load cycles on the A55): `--param=aarch64-ldp-policy=never` took the
  loop from 56 to 42 A55 cycles per 4 taps x 16 outputs, and the
  generated assembly (`tools/gen_fir_a55.py`, scheduled with the
  repository's `tools/a55sched.py`) to 36. The same assembly is as fast
  as the intrinsics under the A78 and N1 models (32 and 16), so there is
  one kernel. Below 16 taps the call overhead outweighs the schedule and
  the intrinsics run.
- **Symmetric taps (folding x[n-k] + x[n-N+1+k]).** Not used: on NEON the
  pre-add is an ASIMD op like the FMLA it saves, so the op count stays the
  same (and the loads double); the half-band designs instead skip their
  zero taps, which halves the work.
- **Half-band decimation.** First version loaded even-sample windows with
  LD2 .2d (4 load cycles each on the A55, 74 A55 cycles/output); now the
  input is split once into even/odd streams with LDR + ZIP1/ZIP2 and the
  FIR core runs on the even stream (25 cycles/output, 5.6x ArmRAL's plain
  decimate-by-2).
- **Streaming driver.** Copying each chunk behind the history costs about
  2 A55 cycles per sample (two cycles per 128-bit store); stages now write
  into the next stage's work buffer, and the first stage reads the
  caller's buffer directly except for the first block of periods (÷4:
  76 -> 50 cycles/output). Partial blocks run as full blocks on a padded
  copy (the 2-output tail was latency-bound).
- **Polyphase (rational, RRC) kernel.** Dot-product form with duplicated
  taps, 8 periods of one phase per pass. Specialising on M (immediate load
  offsets) and pipelining the loads by hand: 3/4 at 35.2 -> 34.1 A55 and
  25.3 -> 18.1 A78-model cycles/output. Specialising without pipelining was
  best under the A78 model (17.6) but worse on the A55 (40.8); the
  pipelined version is within 3% of the best on both.
- **cs16 resampling.** Native int16 half-band kernels were not written:
  the widening SMLAL processes four lanes, the same 0.5 instruction per
  output and tap as the float FMLA, so the cs16 objects convert (exact)
  and reuse the float kernels.
- **Fronthaul.** Width-specialised loops, index tables loaded once per call
  (stores through `uint8_t *` kept the compiler from hoisting them), four
  PRBs per iteration written phase by phase so the in-order A55 overlaps
  the exponent's CLS/SMIN/SMINV/DUP chains (8-bit BFP compress 36 -> 24
  cycles/PRB); 9-bit packing byte-wise with D-form shifts (51 -> 41); 9-bit
  unpacking with a TBL window and per-lane USHL (90 -> 28); mu-law segment
  selection by compare masks feeding one URSHL and one MLA instead of three
  shifts and two selects (8-bit 84 -> 58).
- **Kernel variants.** The A55/A78 selection (per object, from MIDR_EL1 at
  init, overridable) is in place, but no kernel tried was faster on one
  core model and slower on the other by more than a few percent, so both
  variants run the same code (docs/api.md).
