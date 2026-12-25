# Integrating the sync library

`libdsp_sync` (CMake target `cpudsp::sync`, header `dsp/sync.h`) is a C11
library with a plain C API, prefix `dsp_sync_`. Which kernels run (portable
C, NEON tuned for out-of-order cores, generated Cortex-A55 assembly) is
decided inside the library per call; the integer kernels give bit-identical
results on every path, the float ones agree to rounding.

## Build and link

```
cmake -S sync -B build-sync && cmake --build build-sync && ctest --test-dir build-sync
cmake -S sync -B build-a64 -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/aarch64-linux-gnu.cmake   # tests under qemu
```

From the cpu-dsp root the library builds as a subdirectory (switch it off
with `-DCPUDSP_NO_SYNC=ON`). Installed, it provides a CMake package and a
pkg-config file:

```cmake
find_package(cpudsp-sync REQUIRED)
target_link_libraries(my_phy PRIVATE cpudsp::sync)
```

```
cc app.c $(pkg-config --cflags --libs --static cpudsp-sync)
```

As in cpu-fec, the library is compiled with hidden visibility; in the static
archive the internal symbols are made local (`DSP_SYNC_LOCALIZE`, needs
`objcopy`), so only `dsp_sync_*` can be linked. Assembly symbols are
`.hidden`. `-DDSP_SYNC_NO_SIMD` (or cpu-fec's `-DNR5G_NO_SIMD`) in the C
flags gives the portable scalar build. On AArch64 the library needs
Armv8.2-A with the dot product extension (`-mcpu=cortex-a55`; every
Cortex-A55/A65/A75/A76/A77/A78/X1 and later, Neoverse N1 and later).

`sync/examples/cell_search.c` is a complete NR initial search (PSS, CFO
correction, FFT, SSS, PBCH DMRS, RSRP) against the installed library.

## Conventions

- **Samples.** `cf32` is interleaved float I/Q, `cs16` interleaved int16
  I/Q. Lengths and positions count complex samples; buffers need no
  alignment.
- **Frequency-domain inputs** are given in *sequence order*: element n is
  the RE carrying d(n) (SSS/PSS: 127 subcarriers starting at SSB subcarrier
  56; LTE: 62 subcarriers -31..-1, +1..+31; PRACH: the L_RA sequence
  subcarriers).
- **Metrics** are normalised to 0..1 (1 = noiseless, perfectly matched).
- **Return values.** Negative (or `NULL` for constructors) on invalid
  parameters.

## Threads and memory

- `dsp_sync_pss` and `dsp_sync_prach` objects hold scratch memory and
  allocate only at creation: use one per thread.
- Everything else is reentrant and does not allocate, except
  `dsp_sync_cp_cfo_*` and `dsp_sync_dvbs2_frame_sync*` (one temporary
  buffer per call), `dsp_sync_dvbs2_pl_scrambling` (set-up, 0.5 MB
  temporary) and the internal FFT above 1024 points (one buffer per call).
- The internal FFT builds its twiddle table per size on first use and
  publishes it with a compare-and-swap (thread-safe; a race loser frees its
  copy). The per-CPU core-class table used for kernel selection is filled
  with idempotent relaxed atomic stores. No other lazy state.

## Kernel selection (big.LITTLE)

`DSP_SYNC_IMPL_AUTO` resolves per call: `sched_getcpu()` (glibc reads it
from the rseq area) indexes a per-CPU table of core classes filled on
first use from `/sys/devices/system/cpu/cpuN/regs/identification/midr_el1`
(fallback: the kernel-emulated `MIDR_EL1` read). Cortex-A53/A55/A510/A520
get the A55 schedule, everything else the A78 (out-of-order) code. Both
variants use the same instructions and produce identical results, so a
thread that migrates between core types during a call is never wrong, only
runs the other tuning until its next call. `dsp_sync_set_impl()` overrides
the choice process-wide (tests, benchmarks).

## Interfaces for the fft/ and ofdm/ libraries

The sync library does not depend on fft/ or ofdm/; it defines the hooks
through which they plug in, and small internal reference implementations
until they do.

**FFT** (`dsp_sync_fft_fn`): `void fft(void *ctx, int n, int inverse,
const float *in, float *out)` — unnormalised complex DFT, power-of-two n
(64..4096 are requested), cf32, out of place, forward = e^{-j}, inverse =
e^{+j} without 1/N, callable concurrently with different buffers. Used by
the PSS FFT method (`dsp_sync_pss_cfg.fft`, sizes 4 x nfft) and the PRACH
correlation IFFT (`dsp_sync_prach_cfg.fft`, `nifft`, default 1024 for
L = 839 and 256 for L = 139). NULL selects the internal radix-4 FFT
(`dsp_sync_fft`). The OFDM demodulation FFT (SSS/PBCH/PRACH inputs) is the
caller's: the library takes frequency-domain REs.

**Sequences** (ofdm/): the library generates PSS, SSS, Zadoff-Chu and the
38.211 Gold sequence itself at set-up time (`dsp_sync_nr_pss_seq`,
`dsp_sync_nr_sss_seq`, `dsp_sync_lte_pss_seq`, `dsp_sync_lte_sss_seq`,
`dsp_sync_zc`, `dsp_sync_zc_dft`, `dsp_sync_gold`) and accepts
precomputed ones:

| Input | Where | Format |
|---|---|---|
| PSS time-domain replica | `dsp_sync_pss_set_replica(p, nid2, td)` | cf32[nfft], useful part (no CP), any scale |
| PRACH root sequences | `dsp_sync_prach_cfg.zc_freq` | cf32[nroots][L], X_u(k) = DFT of x_u, sequence order |
| PRACH roots | `dsp_sync_prach_cfg.u` | physical root indices; the logical-to-physical table (38.211 Table 6.3.3.1-3/4) and N_CS tables are ofdm/'s |

SSS detection does not take sequences: its fast correlator uses the
m-sequence structure directly.

## Cell search (NR, LTE)

```c
struct dsp_sync_pss_cfg pc = {.rat = DSP_SYNC_NR, .nfft = 128, .fs = 1.92e6,
                              .k0 = DSP_SYNC_K0_DEFAULT, .nseg = 2};
dsp_sync_pss *pss = dsp_sync_pss_new(&pc);          /* once per thread */
struct dsp_sync_pss_peak best[3];
dsp_sync_pss_correlate(pss, x_cs16, n, NULL, best);  /* per-N_ID2 best lag + CFO */
/* correct the CFO (dsp_sync_nco_*), FFT the SSB, then */
dsp_sync_nr_sss_detect(sss_re, pss_re, nid2, 1, &res);   /* N_ID1, ncellid */
dsp_sync_nr_pbch_dmrs_extract(grid_4x240, res.ncellid, dmrs);
int issb = dsp_sync_nr_pbch_dmrs_detect(dmrs, res.ncellid, NULL);
```

- `nseg` > 1 splits the replica into segments combined non-coherently:
  robust to CFO up to about half a subcarrier (test: Pd 0.98 vs 0.60 with
  nseg 1 at 7 kHz CFO, 3-tap, -3 dB) at a ~1.5 dB loss without CFO.
- The `metric` output (`[3][n - nfft + 1]`) lets the caller combine
  several 5 ms or 20 ms windows non-coherently.
- For streaming, overlap consecutive calls by nfft - 1 samples.
- `method`: `DIRECT` (int8, SDOT) or `FFT` (float overlap-save through the
  FFT hook); `AUTO` picks DIRECT for nfft <= 256 and the FFT for longer
  replicas with nseg 1 (docs/design.md).

## CFO, timing, NCO

`dsp_sync_cp_cfo_{cf32,cs16}`: CP correlation timing + CFO (fraction of
a subcarrier), combined over nsym symbols. `dsp_sync_pss_cfo_*`: CFO from
the PSS halves at a known position. `dsp_sync_nco_*`: phase-continuous
mixer with a 64-bit phase accumulator (exact over any length; split calls
continue seamlessly). `dsp_sync_delay_from_pilots`: delay from the phase
slope over DMRS/CRS (two-stage, unambiguous within nfft / (2 spacing)).

## PRACH

```c
int u[] = {129};   /* physical roots (from ofdm/'s logical-to-physical map) */
struct dsp_sync_prach_cfg c = {.L = 839, .ncs = 13, .nroots = 1, .u = u,
                               .npreambles = 64, .scs = 1250};
dsp_sync_prach *p = dsp_sync_prach_new(&c);
int nd = dsp_sync_prach_detect(p, y, nant, nrep, det, 64);   /* y: [nant][nrep][L] */
int ta = dsp_sync_nr_ta(det[0].delay_s, mu);
```

Unrestricted sets. The reported delay is the strongest path in the
preamble's window (round-trip; T_A = delay / (16 * 64 * Tc / 2^mu)). The
threshold follows the per-preamble false-alarm target `pfa` for the
Gamma(nant) statistics of a noise-only bin unless `thresh` is given.

## DVB-S2

`dsp_sync_dvbs2_frame_sync` finds PL headers at any CFO (differential
detection); `dsp_sync_dvbs2_plsc_decode` decodes MODCOD/TYPE without a phase
reference and returns the data-aided CFO and phase; `dsp_sync_dvbs2_pilot_est`
estimates per-pilot-block phases and the CFO over a frame;
`dsp_sync_gardner_*` recovers symbol timing at 2 samples/symbol;
`dsp_sync_pll_*` tracks the residual carrier decision-directed (start it
from the header/pilot phase).
