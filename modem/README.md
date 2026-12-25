# dsp_modem: mapping and soft demapping for 5G NR, LTE and DVB-S2/S2X

Part of cpu-dsp. Bits to constellation symbols and received symbols to
LLRs, for

- **5G NR** (TS 38.211 5.1): pi/2-BPSK, BPSK, QPSK, 16QAM, 64QAM, 256QAM, 1024QAM
- **LTE** (TS 36.211 7.1): BPSK, QPSK, 16/64/256/1024QAM (the same constellations)
- **DVB-S2/S2X** (EN 302 307-1/-2 5.4): QPSK, 8PSK, 16APSK and 32APSK with
  their code-rate dependent ring ratios, 8APSK-L (2+4+2), 4+12 and 8+8
  16APSK, 4+12+16rb and 4+8+4+16 32APSK, the three 64APSK, 128APSK and
  256APSK (ring/angle and explicit-point forms), pi/2-BPSK for VL-SNR:
  all 49 S2X constellations, generated from the standards' text

Features:

- mapping from bits (one per byte, or packed MSB first) to `cf32` or
  `cs16` (Q2.13) symbols at the standard normalisation;
- **exact max-log** soft demapping from `cf32` or `cs16` symbols with a
  per-block noise variance or per-symbol SINR to `int8` or `int16` LLRs at
  cpu-fec's scale (4 x natural LLR, positive = bit 0, +-127), on an
  absolute scale so HARQ soft combining works;
- descrambling fused into demapping (scrambling sequence as packed input);
- hard decisions and EVM;
- NEON kernels for Cortex-A55/A78, bit-identical to the portable C path.

```c
#include "dsp/modem.h"
const dsp_mod_t *m = dsp_mod_nr(DSP_MOD_256QAM);
dsp_mod_map_packed_cs16(m, bits, nsym, y);
dsp_demod_llr_cs16_i8(m, y, nsym, n0, NULL, llr);    /* -> nr5g_ldpc_rate_recover */
const dsp_mod_t *d = dsp_mod_dvb(0, "32APSK 3/4");  /* -> dvb_bit_deinterleave_llr */
```

See [docs/api.md](docs/api.md) for the API and conventions,
[docs/design.md](docs/design.md) for the algorithms, accuracy, error
rates and the performance model, and `examples/modem_ldpc.c` for a chain
with the cpu-fec LDPC code and HARQ.

## Build and test

```
cmake -B build && cmake --build build -j1 && ctest --test-dir build -R modem   # from the cpu-dsp root
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake         # tests run under qemu
cmake -S modem -B build-modem                                                    # standalone
```

`test_modem` checks the constellations against the standards, mapping
round trips, LLRs against a double-precision max-log reference, and that
the NEON kernels equal the C model bit for bit (x86, AArch64 NEON and
AArch64 with `-DDSP_MODEM_NO_SIMD`). `bler_modem` runs end-to-end error
rates with the cpu-fec decoders; `bench_modem` measures throughput on a
real core; `tools/trace_mca.py` and `tools/perf_table.py` give llvm-mca
cycle estimates for Cortex-A55, A78 and Neoverse N1.

## Performance (llvm-mca, cycles per symbol, 1024 symbols per call)

A55 / A78 / Neoverse N1 (LLVM 21 models; N1 as A78-class cross-check),
traced over a full call, against ArmRAL 26.10 traced the same way:

| | this library | ArmRAL |
|---|---|---|
| QPSK demap cs16 > int8 | 2.86 / 0.83 / 0.68 | 3.18 / 0.91 / 0.48 |
| 16QAM demap | 5.08 / 2.18 / 1.98 | 4.58 / 1.80 / 1.12 |
| 64QAM demap | 8.68 / 4.63 / 3.85 | 5.96 / 2.68 / 1.74 |
| 256QAM demap | 13.27 / 7.06 / 5.94 | 7.87 / 3.33 / 2.49 |
| 1024QAM demap | 27.47 / 14.43 / 9.78 | - |
| QPSK map packed > cs16 | 1.61 / 0.93 / 0.59 | 1.96 / 0.93 / 0.57 |
| 16QAM map | 3.57 / 2.52 / 1.39 | 5.90 / 2.12 / 0.82 |
| 64QAM map | 4.50 / 3.00 / 1.31 | 6.92 / 2.38 / 1.33 |
| 256QAM map | 4.23 / 2.95 / 1.28 | 5.42 / 2.12 / 1.45 |
| 8PSK / 16APSK / S2X 32APSK (4+12+16rb) demap | 11.7 / 16.4 / 25.2 (A55) | - |

All kernels, cf32 paths and the per-symbol SINR variants: docs/design.md.

Exact max-log costs more instructions than the threshold approximation
ArmRAL uses for 16-256QAM (1.1-1.8x on A55, ~2x on A78); this library is
faster for QPSK demapping and for mapping on the A55. Its LLRs are within
1 LSB of max-log where ArmRAL's are off by up to 55 LSB; with cpu-fec's
min-sum LDPC decoder that makes no measurable BLER difference (design.md).
