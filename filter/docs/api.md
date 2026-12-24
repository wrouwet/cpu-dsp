# Integrating the filter library

`libdsp_filter` is a C11 library with a plain C API in one header,
`dsp/filter.h`. Kernels (portable C, NEON, the generated Cortex-A55
assembly) are chosen inside the library; cs16 and fronthaul results are
bit-identical on every target, cf32 results agree to float rounding.

## Building and linking

| | |
|---|---|
| Standalone | `cmake -S filter -B build && cmake --build build && ctest --test-dir build` |
| AArch64 | add `-DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake` (tests run under qemu) |
| From the cpu-dsp root | the root `CMakeLists.txt` adds `filter/`; link `cpudsp::filter` |
| Installed | `find_package(cpudsp_filter)` then `target_link_libraries(app PRIVATE cpudsp::filter)`, or `pkg-config --cflags --libs --static dsp_filter` |
| Portable scalar build | `-DCMAKE_C_FLAGS=-DDSP_FILT_NO_SIMD` (same results; used for reference testing) |

The library builds with hidden visibility; in the static archive internal
symbols are made local (`DSP_FILTER_LOCALIZE`, needs objcopy), so only
`dsp_filt_*` and `dsp_fh_*` link. Assembly symbols are `.hidden`.
`BUILD_SHARED_LIBS=ON` builds `libdsp_filter.so`. On AArch64 the code is
compiled with `-mcpu=cortex-a55` (Armv8.2-A) and runs on any Armv8.2-A or
later core. `examples/frontend.c` is a receive chain (DC removal, IQ
correction, decimation, BFP) built against the installed package.

## Objects and streaming

FIR filters and resamplers live in caller-owned memory:

```c
size_t sz = dsp_filt_resamp_size(3, 4, DSP_FILT_CF32);     /* 30.72 -> 23.04 Msps */
void *mem = aligned_alloc(16, (sz + 15) & ~15);
dsp_filt_resamp *r = dsp_filt_resamp_init(mem, 3, 4, DSP_FILT_CF32);
for (;;) {                                                  /* any block sizes */
    size_t n_out = dsp_filt_resamp_cf32(r, in, n_in, out); /* out: max_out(r, n_in) */
    ...
}
free(mem);                                                  /* no destroy call */
```

- `*_init` returns NULL for unsupported parameters or misaligned memory.
- The object keeps the filter history and the output phase: a stream cut
  into blocks of any sizes (1 sample upward) gives the same samples as one
  call (`test_fir`, `test_resamp` check this with random block sizes;
  cf32 sums may differ in the last float bit because block boundaries
  change which kernel path computes an output).
- Outputs come in whole periods (L outputs per M inputs of each stage), so
  a call may return slightly fewer or more than n_in * up / down; size the
  output buffer with `dsp_filt_resamp_max_out`.
- One object per stream and thread; no global state, no lazy
  initialisation. The small state structs (`dsp_filt_dc`, `dsp_filt_agc`,
  `dsp_filt_iq_est`) are declared in the header and can live anywhere.
- `in` and `out` must not overlap.

Filters are causal (`y[n] = sum h[k] x[n-k]`); `dsp_filt_resamp_delay`
gives the group delay in input samples (all designs are linear phase).
For RRC TX followed by RX_DECIM from reset, output k + span is symbol k.

## Kernel selection (AArch64)

Every object has a kernel variant, `DSP_FILT_CPU_A55` or
`DSP_FILT_CPU_A78`, set at `*_init` from MIDR_EL1 of the calling core
(`dsp_filt_detect_cpu`: A53/A55/A510/A520 -> A55, others -> A78; Linux
emulates the MIDR read, `HWCAP_CPUID`). `dsp_filt_*_set_cpu` overrides it.
Every variant is correct on every core, so a thread that migrates between
big and LITTLE cores stays correct; the choice only affects speed, and it
costs nothing per call (one field in the object). Stateless functions
(conversions, fronthaul, corrections) have one kernel.

In this release the two variants run the same code: for each kernel the
A55-scheduled version (the generated FIR core, the phase-ordered fronthaul
loops) was measured under the llvm-mca Cortex-A78 and Neoverse-N1 models
and was no slower than the alternatives tried (compiled intrinsics, LD2
windows, LDP Q loads), so a separate A78 path would only add code. The
selection is kept in the API and the objects so that a variant can be
added without an interface change; docs/performance.md lists what was
compared.

## Numeric conventions

| | |
|---|---|
| cs16 FIR | Q15 taps, exact 32-bit sum, `(sum + 2^14) >> 15` saturated; init rejects sum of \|h\| > 65535 |
| cs16 resamplers | cs16 -> cf32 exact (x / 32768), float kernels, back with round-to-nearest-even and saturation |
| float -> int | `sat(round_half_even(x * scale))`, NaN -> 0 (FCVTNS, `rintf`) |
| cs16 -> cs8 | `sat8((x + 128) >> 8)` |
| 12-bit packing | the 12 MSBs of Q15, `sat12((x + 8) >> 4)`; BE (O-RAN) or LE (SDR "sc12") byte order |
| IQ correction cs16 | `y = sat16(x + sat16((w conj(x) + 2^14) >> 15))`, \|w_re\|, \|w_im\| <= 0.5 |
| DC (cs16) | subtracts the rounded estimate with saturation; the estimate is updated per 64 samples |
| BFP / mu-law | O-RAN WG4 CUS Annex A, see [fronthaul.md](fronthaul.md) |
