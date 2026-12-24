# cpu-dsp FFT

FFTs for 5G NR, LTE and DVB baseband processing on Arm CPUs, tuned for
the in-order Cortex-A55 and the out-of-order Cortex-A78, with a portable
C path that builds and passes the same tests everywhere.

- **Complex FFT/IFFT**, cf32 and cs16 (Q15): powers of two 16..8192 (OFDM
  128..4096, DVB-T/T2 2K/4K/8K) and every n = 2^a 3^b 5^c up to 8192 with
  a >= 2: the DFT-s-OFDM sizes M = 12 * 2^a 3^b 5^c up to 3300 (273 PRB),
  LTE's 1536 and NR's 3072/6144.
- **Real FFT** (f32 and int16), powers of two 32..8192.
- **Batches with strides** (a slot of 14 OFDM symbols in one call, CP
  removal through the input distance), in place or out of place, caller
  work buffers so threads can share plans.
- **Documented Q15 scaling**: output = DFT * 2^-shift with a plan-time
  shift (default 1/n, overflow-free for |x| <= 1), SQNR table in
  [docs/api.md](docs/api.md).

```c
#include <dsp/fft.h>
dsp_fft_plan *p = dsp_fft_plan_create(2048, DSP_FFT_CF32, DSP_FFT_FORWARD, NULL);
dsp_fft_execute_batch(p, rx + cp, 2048 + cp, grid, 2048, 14);   /* 14 symbols */
dsp_fft_plan_destroy(p);
```

## Speed

Cycles per transform from llvm-mca on the executed instruction stream of
one transform (tools/fft_mca.py; no caches), against Arm RAN Acceleration
Library 26.10 (NEON build, the same method):

| | n | A55 cpu-dsp | A55 ArmRAL | A78 model cpu-dsp | A78 model ArmRAL |
|---|---:|---:|---:|---:|---:|
| cf32 | 1024 | 11174 | 36885 | 13562 | 15555 |
| cf32 | 4096 | 50714 | 167179 | 63886 | 71594 |
| cs16 | 1024 | 7791 | 44004 | 5721 | 18842 |
| cs16 | 4096 | 35245 | 191990 | 26170 | 83720 |
| cf32 DFT-s | 1200 | 15676 | 48315 | 17070 | 19759 |
| cf32 DFT-s | 12 | 225 | 396 | 129 | 160 |

All sizes and types, the Neoverse-N1 model and accuracy: [docs/results.md](docs/results.md).
How the A55 kernels are generated and why one kernel set serves both
cores: [docs/design.md](docs/design.md), [docs/api.md](docs/api.md).

## Build

```
cmake -S fft -B build && cmake --build build && ctest --test-dir build      # x86/portable
cmake -S fft -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake   # from the repo root
cmake --build build-a64 && ctest --test-dir build-a64                         # under qemu
```

The library is `libdsp_fft` (CMake `cpudsp::fft`, pkg-config `dsp_fft`);
from the cpu-dsp root it is built with the rest. `examples/ofdm_dfts.c`
runs an NR uplink slot (DFT-s precoding, OFDM, batch receiver) against an
installed copy.

Tests: `test_fft` checks every supported size and type in both directions
against a double-precision DFT with SNR thresholds; `test_fft_api` checks
arguments, batches, work buffers, round trips and that kernel choices
agree. Tools: `tools/gen_fft_a55.py` (regenerates `src/fft_a55.S`),
`tools/fft_mca.py`, `tools/mca_tables.py`, `bench/armral_fft.c`.
