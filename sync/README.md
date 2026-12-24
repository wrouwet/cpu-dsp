# sync: receiver synchronisation and detection for Arm CPUs

The second cpu-dsp library: the search and estimation kernels of a 5G NR,
LTE or DVB-S2 receiver, specialised for the Cortex-A55 (in-order, one
128-bit NEON pipe) and the Cortex-A78 (out-of-order, two pipes), with a
portable C path that builds and passes the tests everywhere.

| Area | Functions | Spec |
|---|---|---|
| NR/LTE cell search | PSS time-domain search (3 N_ID2, timing, fractional CFO), SSS (336/1008 NR, 336/1008 LTE hypotheses, subframe 0/5), PBCH DMRS i_SSB (8 hypotheses) | TS 38.211 7.4.2, 7.4.1.4; TS 36.211 6.11 |
| CFO / timing | CP correlation, PSS-half fine CFO, 64-bit exact NCO mixer (cf32, cs16), delay from the DMRS/CRS phase slope | |
| PRACH | Zadoff-Chu correlation in the frequency domain, PDP, Gamma-statistics threshold, cyclic-shift preambles, delay / T_A; L = 839, 139 (571, 1151) | TS 38.211 6.3.3, TS 36.211 5.7 |
| DVB-S2 | PL header sync (differential SOF + PLSC), phase-free PLSC decoding ((64,7) code, 128 hypotheses x CFO grid), pilot-aided CFO, PL scrambling, Gardner timing recovery, decision-directed PLL (QPSK..32APSK) | EN 302 307-1 5.5 |
| Measurements | RSRP / noise / SINR from reference REs, RSSI, RSRQ, powers | TS 38.215 |

API: [docs/api.md](docs/api.md) (header `dsp/sync.h`, target
`cpudsp::sync`, pkg-config `cpudsp-sync`). Design and measurements:
[docs/design.md](docs/design.md). Example: [examples/cell_search.c](examples/cell_search.c).

## Build and test

```
cmake -S sync -B build-sync && cmake --build build-sync -j && ctest --test-dir build-sync
cmake -S sync -B build-a64 -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/aarch64-linux-gnu.cmake
cmake --build build-a64 -j && ctest --test-dir build-a64          # qemu-aarch64
CFLAGS=-DDSP_SYNC_NO_SIMD cmake -S sync -B build-scalar ...           # portable C
```

From the repository root the library is built as a subdirectory.

## How fast

llvm-mca cycle estimates (tools/mca_trace.py: executed basic blocks under
qemu x llvm-mca steady-state cost per block; no caches). See
docs/design.md for the method, the per-kernel numbers and ArmRAL.

| Workload | A55 cycles | A78 cycles |
|---|---|---|
| NR PSS search, 20 ms at 1.92 Msps (3 N_ID2, every lag) | 5.70 M | 2.75 M |
| NR PSS search, 20 ms at 3.84 / 7.68 Msps | 19.3 M / 49.5 M | 9.1 M / 23.0 M |
| NR SSS 336 / 1008 hypotheses | 69 k / 204 k | 33 k / 96 k |
| PBCH DMRS (8 hypotheses) | 54 k | 23 k |
| PRACH L = 839, 64 preambles, per antenna | 112 k | 81 k |
| DVB-S2 PL frame sync per normal frame + PLSC | 3.69 M | 1.25 M |

Against ArmRAL 26.10 building the same PSS correlation from
`armral_cmplx_vecdot_*` / `armral_corr_coeff_i16`: 9.5-19x fewer A55
cycles, 6-19x fewer A78 cycles.

## Verification

Every detector is checked against a double-precision reference with
AWGN, multipath and CFO, with thresholds (test/): detection probability at
a measured false-alarm rate, timing and CFO errors. The int8 SDOT PSS path
detects exactly as often as the double reference (e.g. Pd 0.80 / 0.80 at
-9 dB, 1.00 / 1.00 at -6 dB); the fast SSS detectors reproduce the
brute-force decisions and metrics in every trial. Numbers in docs/design.md.
