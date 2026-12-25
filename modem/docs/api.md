# Integrating dsp_modem

`dsp_modem` maps bits to constellation symbols and demaps received
symbols to soft bits (LLRs) for 5G NR (TS 38.211 5.1), LTE (TS 36.211
7.1) and DVB-S2/S2X (EN 302 307-1/-2 5.4). It is a C11 library with a
plain C API, one header (`dsp/modem.h`), and the same conventions as the
cpu-fec channel-coding library, so its output feeds `nr5g_ldpc_rate_recover`,
`lte_turbo_rate_recover`, `dvb_bit_deinterleave_llr` and the decoders
directly.

## Library and build

| | |
|---|---|
| Header | `dsp/modem.h` (`extern "C"`, includes in any order with the other cpu-dsp headers) |
| Library | `libdsp_modem.a` (or `.so` with `-DBUILD_SHARED_LIBS=ON`), CMake target `cpudsp::modem` |
| Exports | `dsp_mod_*`, `dsp_demod_*` only (hidden visibility; the static archive is localised) |
| Package | `find_package(cpudsp_modem)`, pkg-config `dsp_modem` |

```cmake
find_package(cpudsp_modem REQUIRED)
target_link_libraries(my_phy PRIVATE cpudsp::modem)
```
```
cc app.c $(pkg-config --cflags --libs --static dsp_modem)
```

Inside cpu-dsp the library builds with the rest (`add_subdirectory(modem)`
from the root); `cmake -S modem` builds it standalone.
`examples/modem_ldpc.c` is a PDSCH-style chain with cpu-fec (LDPC, rate
matching, 64QAM, descrambling, HARQ combining) against the installed
libraries.

Targets: AArch64 (NEON kernels, Armv8.2-A: built with `-mcpu=cortex-a55`;
runs on any Armv8.2-A or later core) and a portable C path everywhere
else (`-DDSP_MODEM_NO_SIMD` forces it on Arm). The NEON kernels are
bit-identical to the C path, so a stack tested on x86 behaves the same on
Arm.

## Conventions

- **Bits**: one per byte (0/1), or packed 8 per byte MSB first
  (`*_packed_*`). Bit k of the stream belongs to symbol k / Qm; the first
  bit of a symbol is its label's MSB (b(i) with the lowest i in TS 38.211;
  the MSB of the parallel sequence in EN 302 307).
- **Symbols**: `dsp_cf32_t` (float) or `dsp_cs16_t` in Q2.13
  (`DSP_CS16_ONE` = 8192 is 1.0), at the standards' normalisation: unit
  average energy (DVB: the "E = 1" option; the constellations given as
  explicit points in EN 302 307-2 are scaled to unit energy too). Q2.13,
  as ArmRAL uses, leaves room for 1024QAM's outer points (1.19) and APSK
  rings up to 1.7 plus noise; Q1.15 would not.
- **LLRs**: `int8_t` or `int16_t`, positive means bit 0,
  **4 x the natural LLR** ln P(b=0|x)/P(b=1|x) (1 LSB = 0.25), saturated
  to +-127 (int16: +-32767); -128 is never produced. This is the scale
  cpu-fec's decoders are tuned for.
- **The scale is absolute**: the LLRs come from the noise variance you
  pass, never from per-block normalisation, so LLRs of different
  transmissions add correctly in a HARQ buffer (`test/bler_modem.c` checks
  that two transmissions at different SNRs combine as with a float
  demapper).
- **Noise**: `n0` = E|n|^2, the complex noise variance per symbol at the
  demapper input, for the whole block; or `sinr[k]` = 1/n0 per symbol
  (then `n0` is ignored). Symbols must be unbiased: for an MMSE equaliser
  output x = mu s + e pass x / mu and sinr = mu^2 / var(e). (A biased
  input scales every distance and gives wrong LLR magnitudes.)
- **Lengths** are in symbols (`nsym`); LLR and bit buffers hold
  nsym * Qm entries.
- Everything is reentrant, allocates nothing and keeps no state;
  descriptors are const objects with static storage.

## Schemes

```c
const dsp_mod_t *m = dsp_mod_nr(DSP_MOD_256QAM);      /* TS 38.211 5.1 */
const dsp_mod_t *l = dsp_mod_lte(DSP_MOD_64QAM);      /* TS 36.211 7.1 (same points) */
const dsp_mod_t *d = dsp_mod_dvb(0, "32APSK 3/4");    /* frame 0 normal, 1 short, 2 medium */
int qm = dsp_mod_bits(m);                             /* bits per symbol */
const dsp_cf32_t *pts = dsp_mod_points(m);            /* 2^Qm points in label order */
```

3GPP: `DSP_MOD_PI2_BPSK`, `DSP_MOD_BPSK`, `DSP_MOD_QPSK`, `DSP_MOD_16QAM`,
`DSP_MOD_64QAM`, `DSP_MOD_256QAM`, `DSP_MOD_1024QAM`. pi/2-BPSK rotates
odd symbols by j counting from the first symbol of each call;
`DSP_MOD_PI2_BPSK_ODD` starts at an odd index (for a call that continues
a sequence mid-way).

DVB takes the MODCOD names of EN 302 307-2 Table 9a, as cpu-fec's
`dvb_bil_pattern()` does: `"QPSK 3/4"`, `"8PSK 3/5"`, `"16APSK 2/3"` and
`"32APSK 3/4"` (S2, ring ratios of EN 302 307-1 Tables 9/10),
`"2+4+2APSK 100/180"`, `"4+12APSK 26/45"`, `"8+8APSK 90/180"`,
`"8+8APSK 18/30"`, `"4+12+16rbAPSK 2/3"`, `"4+8+4+16APSK 128/180"`,
`"16+16+16+16APSK 128/180"`, `"8+16+20+20APSK 7/9"`,
`"4+12+20+28APSK 132/180"`, `"128APSK 135/180"`, `"256APSK 116/180"`,
`"256APSK 20/30"`, ... and `"pi/2 BPSK 1/5 medium"` (VL-SNR). The frame
matters where normal and short frames use different ring ratios
(4+12APSK 7/15 exists only for short frames; 4+12+16rbAPSK 2/3 differs).
The bit interleaver stays in cpu-fec: map the output of
`dvb_bit_interleave`, demap and pass the LLRs to
`dvb_bit_deinterleave_llr`.

## Mapping

```c
dsp_mod_map_cs16(m, bits, nsym, y);          /* one bit per byte */
dsp_mod_map_packed_cf32(m, packed, nsym, x); /* packed MSB first */
```

## Soft demapping

```c
dsp_demod_llr_cs16_i8(m, y, nsym, n0, NULL, llr);      /* block noise variance */
dsp_demod_llr_cf32_i8(m, x, nsym, 0, sinr, llr);       /* per-symbol SINR */
dsp_demod_llr_cs16_i16(m, y, nsym, n0, NULL, llr16);
dsp_demod_llr_cs16_i8_descr(m, y, nsym, n0, NULL, c, llr);  /* + descrambling */
```

Max-log-MAP, exact (not an approximation of max-log): square QAM by its
per-bit piecewise-linear functions, PSK/APSK by the minimum over the
constellation (folded to one quadrant where the labelling allows). The
cf32 paths compute in float and are within the final rounding (0.5 LSB)
of a double-precision max-log demapper; the cs16 paths compute in int16
lanes and are within about 1 LSB, more at SNRs far above the scheme's
operating point (see design.md).

Descrambling: `c` is the scrambling sequence c(n) (TS 38.211 5.2.1,
36.211 7.2) packed MSB first, bit k for LLR k; the LLR of bit k is negated
where c(k) = 1. Generate c(n) with the OFDM library's Gold-sequence
generator (or any other); the demapper only consumes it.

## Hard decisions and EVM

```c
dsp_demod_hard_cs16(m, y, nsym, bits);     /* nearest point, one bit per byte */
float e = dsp_demod_evm_cf32(m, x, nsym);  /* mean |x - nearest|^2; EVM = sqrt(e) */
```

These are scalar (the soft demappers are the hot path).
