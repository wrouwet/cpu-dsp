# Integrating the cpu-dsp FFT library

`dsp_fft` is a C11 library with a plain C API (`#include <dsp/fft.h>`).
It computes complex and real FFTs for 5G NR, LTE and DVB baseband
processing: OFDM modulation and demodulation, DFT-s-OFDM (SC-FDMA)
transform precoding, PRACH and synchronisation correlations. Which
kernels run underneath (portable C, NEON intrinsics, generated
Cortex-A55 assembly) is decided inside the library; all of them give the
same bits on a given machine.

## Library, package, symbols

| | |
|---|---|
| Header | `dsp/fft.h` |
| Library | `libdsp_fft.a` (or `libdsp_fft.so` with `-DBUILD_SHARED_LIBS=ON`) |
| CMake | `find_package(cpudsp_fft)`, target `cpudsp::fft`; as a subproject `add_subdirectory(fft)` |
| pkg-config | `dsp_fft` (`pkg-config --cflags --libs --static dsp_fft`) |
| Exported symbols | `dsp_fft_*` only (hidden visibility; the static archive's internal symbols are made local, `DSP_FFT_LOCALIZE`) |

`fft/CMakeLists.txt` builds standalone (`cmake -S fft -B build`) or from the
cpu-dsp root. `fft/examples/` builds against an installed copy.

## Sizes and types

| Type | Meaning | Sizes |
|---|---|---|
| `DSP_FFT_CF32` | complex float32 in, complex float32 out | n = 2^a 3^b 5^c, a >= 2, 12 <= n <= 8192 |
| `DSP_FFT_CS16` | complex Q15 in, complex Q15 out | as cf32 |
| `DSP_FFT_RF32` | forward: n float -> n/2+1 bins; inverse: n/2+1 bins -> n float | powers of two 32..8192 |
| `DSP_FFT_RS16` | as rf32 with Q15 samples | powers of two 32..8192 |

That covers every OFDM size of LTE and NR (128..4096, 1536, 3072, 6144),
DVB-T/T2 (2K, 4K, 8K), and all DFT-s-OFDM sizes M = 12 * 2^a 3^b 5^c up to
3300 (273 PRB). `dsp_fft_supported(n, type)` answers for any n.

Complex samples are interleaved (`dsp_cf32_t {float re, im}`,
`dsp_cs16_t {int16_t re, im}`).

## Definitions and scaling

```
forward  X[k] = sum_t x[t] exp(-2 pi i k t / n)
inverse  x[t] = sum_k X[k] exp(+2 pi i k t / n)
```

Float transforms are not normalised: `inverse(forward(x)) = n x`.

Fixed-point transforms return the transform above times `2^-shift`.
`dsp_fft_opts.shift` (0..ceil(log2 n), default ceil(log2 n)) is chosen
per plan:

- **Powers of two (Q15 engine).** The transform is a cascade of log2 n
  radix-2 levels; the first `shift` levels halve, the others saturate.
  With the default (1/n) nothing can overflow as long as every input
  sample has modulus <= 1.0 (|x| <= 32767). `shift = log2(n)/2` keeps the
  signal power (an OFDM demodulator at 1/sqrt(n)), with saturation if the
  output peaks exceed full scale. Real transforms count their pre/post
  processing as one level (the last for the forward, the first for the
  inverse transform).
- **Other sizes** (DFT-s-OFDM, 1536, 3072, 6144) compute in float and
  round once at the end, saturating: `shift` is just the output scale and
  any value works if the result fits.

SQNR against a double-precision DFT (from `test_fft -v` on AArch64, 1/n:
uniform full-scale input, |re|, |im| <= 0.7; 1/sqrt n: Gaussian input at
0.06 full scale rms):

| n | cs16 1/n | cs16 1/sqrt n | rs16 fwd 1/n | rs16 inv 1/n |
|---:|---:|---:|---:|---:|
| 12 | 79.5 | 77.1 | | |
| 128 | 65.9 | 60.9 | 65.7 | 62.0 |
| 300 | 63.7 | 77.9 | | |
| 1024 | 57.4 | 54.3 | 56.8 | 52.6 |
| 1200 | 57.7 | 77.3 | | |
| 2048 | 53.8 | 54.3 | 53.8 | 50.0 |
| 3240 | 56.1 | 75.7 | | |
| 4096 | 51.2 | 51.1 | 50.8 | 46.6 |
| 8192 | 47.8 | 51.0 | 47.7 | 44.1 |

cf32/rf32 reach 137-144 dB for every size. docs/results.md has the full
table and the comparison with ArmRAL.

## Plans and execution

```c
dsp_fft_plan *p = dsp_fft_plan_create(2048, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL);
dsp_fft_execute(p, in, out);                 /* one transform, in == out allowed */
dsp_fft_execute_batch(p, in, n + cp, out, n, 14);   /* a slot of 14 OFDM symbols */
dsp_fft_plan_destroy(p);
```

- A plan owns its twiddles and is immutable after creation. Create plans
  at start-up; creation allocates, execution never does.
- `dsp_fft_execute_batch(p, in, in_dist, out, out_dist, count)` runs
  `count` transforms, input t at `in + t*in_dist` and output t at
  `out + t*out_dist`, distances in samples of the input/output type
  (complex samples, or real samples on the time side of a real
  transform). Symbols with a cyclic prefix: point `in` at the first
  sample after the first CP and use `in_dist = n + cp` (equal CPs; for
  the longer first CP of each half subframe call it per symbol or per
  run of equal CPs). In place when `in == out` and the distances match.
- **Threads.** `dsp_fft_execute` uses a work buffer inside the plan and
  must not run concurrently on one plan. To share a plan between threads,
  give each thread its own buffer of `dsp_fft_work_size(p)` bytes
  (16-byte aligned) and call `dsp_fft_execute_ws` /
  `dsp_fft_execute_batch_ws`. Twiddles are only read.
- In place for real transforms: the buffer holds n/2+1 complex samples.

## Kernel selection (Cortex-A55 / Cortex-A78)

`dsp_fft_opts.core`:

| Value | Kernels |
|---|---|
| `DSP_FFT_CORE_AUTO` (default) | the generated A55-scheduled assembly, on every core |
| `DSP_FFT_CORE_A55` | same as AUTO |
| `DSP_FFT_CORE_A78` | NEON intrinsics scheduled by the compiler |

All choices give identical bits (`test_fft_api` checks every type on 14
sizes), so the choice is about speed only and can never change a result.

Why AUTO needs no CPU detection: the A55 kernels are software-pipelined
for an in-order core, and an out-of-order core simply executes them out
of order. On the llvm-mca Cortex-A78 model they are within 0.5% of the
compiler-scheduled kernels, and 5-7% faster on the Neoverse-N1 model (an
A76/A78-class core with two 128-bit pipes; LLVM 21's `-mcpu=cortex-a78`
uses the Cortex-A57 scheduling model, so N1 is the closer reference).
One kernel set that is best on both kinds of core is the safest answer
for big.LITTLE SoCs, where the scheduler moves a thread between A55 and
A78 cores at any time: there is nothing to detect, cache or get wrong
after a migration, and no per-call cost. `DSP_FFT_CORE_A78` stays
available per plan for measurements on real hardware; if a later
A78-specific kernel set wins, AUTO can switch per call through a cheap
check (`getcpu` via the vDSO and a per-CPU table built at plan creation)
without changing the API.

## Build options

| Option | Default | Effect |
|---|---|---|
| `BUILD_SHARED_LIBS` | OFF | build `libdsp_fft.so` |
| `DSP_FFT_LOCALIZE` | ON | static library: make internal symbols local (needs objcopy) |
| `-DDSP_FFT_NO_SIMD` or `-DNR5G_NO_SIMD` in `CMAKE_C_FLAGS` | off | portable C only (scalar Stockham, float internals for Q15) |

On AArch64 the library is compiled with `-mcpu=cortex-a55` (Armv8.2-A;
the Q15 multiplies use the RDM instructions). x86 builds use the portable
engine; results there differ from AArch64 only in float rounding (cf32)
and in the Q15 arithmetic (float internals instead of the Q15 engine).
