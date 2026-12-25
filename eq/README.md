# dsp_eq: channel estimation and MIMO equalization

Part of cpu-dsp. Receiver equalization for OFDM (5G NR, LTE): ZF, MMSE
and MMSE-IRC for 1, 2, 4, 8 receive antennas and 1 to 4 layers, with the
channel per RE or shared over groups of REs, plus the channel estimation
that feeds it (LS at DM-RS/CRS pilots with CDM despreading, linear and
Wiener frequency interpolation, time interpolation, noise variance and
covariance estimation). Output: unbiased symbols and the absolute per-RE
post-equalization noise variance a soft demapper needs (`docs/api.md`).

Fastest on the Cortex-A55: the hot kernels are assembly generated and
scheduled for its in-order pipeline (`tools/gen_eq_a55.py`), bit-identical
to the C/NEON kernels, which also build as portable scalar C everywhere.

```
cmake -S eq -B build-eq && cmake --build build-eq && ctest --test-dir build-eq
cmake -S eq -B build-eq-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake   # qemu tests
```

Inside cpu-dsp the root CMakeLists adds it (`add_subdirectory(eq)`); the
target is `cpudsp::eq` (`libdsp_eq`), the header `dsp/eq.h`, the package
`cpudsp_eq`, the pkg-config file `dsp_eq.pc`; `examples/` builds against
the installed library. Only `dsp_eq_*` symbols are exported.

## Speed

llvm-mca (LLVM 21) cycles per RE of one `dsp_eq_mimo` call on 3276 REs
(one 273-PRB symbol), traced end to end under qemu
(`tools/mca_table.py`): Cortex-A55, Cortex-A78, and Neoverse N1 as an
A78-class cross-check (LLVM models `-mcpu=cortex-a78` with its Cortex-A57
scheduling model: 3-wide, q-form FP as two uops at FMLA latency 10; the N1
model is A76-derived like the A78). "layers x rx" as in ArmRAL's
`armral_solve_<layers>x<rx>`. MMSE `/12`: one channel matrix per PRB.

| layers x rx | ZF | MMSE (A55 / A78 / N1) | MMSE-IRC | MMSE /12 |
|---|---:|---:|---:|---:|
| 1x1 (MRC) | | **5.3** / 5.2 / 2.8 | 20.1 | 11.2 |
| 1x2 (MRC) | | **8.1** / 8.1 / 4.1 | 30.5 | 14.6 |
| 1x4 (MRC) | | **13.3** / 14.1 / 6.6 | 74.3 | 18.2 |
| 1x8 (MRC) | | **27.2** / 26.6 / 12.0 | 362 | 28.3 |
| 2x2 | 24.4 | **29.9** / 28.6 / 14.0 | 59.6 | 20.5 |
| 2x4 | 38.2 | **42.9** / 44.8 / 20.8 | 147 | 23.3 |
| 2x8 | 57.7 | **61.5** / 72.8 / 33.5 | 627 | 49.2 |
| 3x4 | 91.4 | **103** / 83.0 / 45.6 | 253 | 36.1 |
| 4x4 | 184 | **203** / 157 / 90.8 | 452 | 68.3 |
| 4x8 | 354 | **408** / 268 / 162 | 1345 | 163 |

(ZF, IRC and /12 columns: A55. One layer: ZF = MMSE = MRC.)

Per slot, 273 PRB x 12 data symbols (39312 REs), A55, equalization only:
1x1 0.21 Mcycles, 1x2 0.32, 1x4 0.52, 2x2 MMSE 1.18, 2x4 1.69, 4x4 MMSE
7.98 (per RE) or 2.68 (channel per PRB). Channel estimation per symbol,
antenna and port (A55): LS 6.8 cycles per pilot, linear interpolation 4.6
cycles per subcarrier, noise estimate 10.7 per pilot.

Generated assembly against the best C/NEON build of the same kernels
(GCC 15, `-mcpu=cortex-a55`), A55: 1x1 7.5 -> 5.3, 1x2 13.0 -> 8.1, 1x4
20.3 -> 13.3, 2x2 MMSE 37.2 -> 29.9, 2x4 51.2 -> 42.9, 2x8 140 -> 61.5,
3x4 111 -> 103. On the A78 and N1 models the assembly is as fast or
faster in every configuration (1x1 6.0 -> 5.2 on A78, 2x8 MMSE 89.6 ->
72.8), so there is one kernel set and no run-time CPU selection.

### Against ArmRAL 26.10

ArmRAL has the pieces, not the whole: a batched Hermitian inverse
(`armral_cmplx_hermitian_mat_inverse_batch_f32`, 2x2/3x3/4x4) and
`armral_solve_*` (x = G y, float G, cs16 y and x, num_sc_per_g 1, 4 or
6). The Gram matrix, regularization, G = A^-1 H^H and the noise variance
are left to the caller and are **not** counted below, so the ArmRAL
column is a lower bound for an ArmRAL receiver. Same llvm-mca method,
3264 REs, A55 (A78 / N1 in brackets), `bench/armral_vs_eq.c`:

| | ArmRAL (pieces) | dsp_eq (complete) |
|---|---:|---:|
| 1x2, G given vs MRC from H | solve 13.9 (6.5 / 3.9) | **8.1** (8.1 / 4.1) |
| 1x4 | solve 18.2 (11.0 / 6.4) | **13.3** (14.1 / 6.6) |
| 2x2 per RE | inverse 25.1 + solve 15.9 = 41.0 (29.1 / 12.6) | **29.9** (28.6 / 14.0) |
| 2x4 per RE | inverse 25.1 + solve 22.0 = 47.1 (35.1 / 16.3) | **42.9** (44.8 / 20.8) |
| 4x4 per RE | inverse 91.1 + solve 45.3 = **136** (121 / 65) | 203 (157 / 91) |
| 2x2, 4 REs per matrix | inverse/4 6.3 + solve 14.8 = **21.1** | 30.8 |
| 4x4, 4 REs per matrix | inverse/4 22.8 + solve 39.1 = **61.9** | 150 |

On the A55, dsp_eq computes the complete 1- and 2-layer receiver faster
than ArmRAL performs only its inverse and solve steps. At 4 layers, and
when one channel matrix serves 4 REs, ArmRAL's inverse + apply is faster
than dsp_eq's complete kernel. The Gram matrix and G = A^-1 H^H that
ArmRAL leaves to the caller are about 400 more q-form ops per four 4x4
REs, roughly 100 A55 cycles per RE (an estimate, not measured), which
would put a complete ArmRAL 4x4 receiver near 240. On the
N1 model ArmRAL's partial pipeline is slightly ahead for 2x2 and 2x4.
Accuracy (`armral_vs_eq check`, MMSE error relative to the
post-equalization noise, mean / worst RE): both are 70 to 130 dB below
the noise on iid channels. On correlated 4x4 channels ArmRAL's 4x4
inverse loses accuracy: at 30 dB -60 / -30 dB against dsp_eq's -76 /
-56 dB. ArmRAL's cs16 solve interface caps the output at about 70 dB
SNR (Q3.12).

## Accuracy

`eq_test` compares every configuration with a double-precision reference
(ZF/MMSE/IRC, channel per RE and per 4/6/12 REs, iid, TS 36.101 medium
and high correlation, deep fades, -5/10/30 dB SNR, a strong interferer
for IRC). The metric is the implementation error relative to the noise
the equalizer itself reports, `|x - x_ref|^2 / nvar_ref`: worst-case mean
over the channel classes (NEON build), and the worst single RE.

| layers x rx | ZF mean / max | MMSE mean / max | MMSE-IRC mean / max |
|---|---:|---:|---:|
| 1x1 | -82 / -69 dB | -82 / -68 | -97 / -76 |
| 1x4 | -77 / -65 | -76 / -63 | -64 / -47 |
| 2x2 | -74 / -48 | -61 / -39 | -53 / -27 |
| 2x4 | -74 / -49 | -66 / -46 | -56 / -33 |
| 4x4 | -80 / -58 | -58 / -39 | -48 / -28 |
| 4x8 | -94 / -82 | -51 / -31 | -41 / -17 |

So the float implementation costs less than 0.01 dB of SNR on average.
The reported `nvar` is within 1% (relative) of the reference except for
4x8 (2.5%). ZF on strongly correlated channels (`cond(H)` ~ 1e3) is out
of float range because `H^H H` squares the condition number (reported,
not checked: use MMSE). LDL^H pivots use two Newton steps after FRECPE:
with one, the 2x2 MMSE error rose from -61 to -50 dB and IRC deep fades
exceeded the noise (`docs/design.md`).

End to end (`eq_chain`): a slot through DM-RS type 1 with CDM ports
(TDL-like 6-tap channel, 100 ns RMS delay spread at 30 kHz), LS,
interpolation, noise estimate, MMSE, and a max-log demapper. The library
and a double-precision equalizer fed the same channel estimates give
identical bit errors and EVM in every case:

| case | BER float = double | perfect CSI | EVM | E\|x-s\|^2/nvar |
|---|---:|---:|---:|---:|
| 1x1 16QAM 22 dB | 1.53e-2 | 1.17e-2 | -13.5 dB | 1.37 |
| 1x2 16QAM 16 dB | 2.63e-2 | 1.79e-2 | -11.4 dB | 1.33 |
| 2x2 16QAM 22 dB | 1.11e-2 | 8.1e-3 | -14.2 dB | 1.50 |
| 2x4 16QAM 14 dB | 1.17e-2 | 7.4e-3 | -14.8 dB | 1.38 |
| 4x4 QPSK 14 dB | 9.5e-3 | 5.5e-3 | -8.9 dB | 1.76 |
| 4x4 16QAM 24 dB, Wiener | 7.2e-3 | 4.6e-3 | -15.9 dB | 1.52 |

The perfect-CSI 4x4 result matches an independent numpy simulation
(0.55% vs 0.67% BER). The gap to perfect CSI is channel estimation (LS
with FD-OCC despreading; at 330 ns delay spread, `eq_chain run ... 0.01`,
the leakage between CDM ports limits the estimates at high SNR). nvar
excludes the estimation error, hence the calibration ratio above 1.

## Layout

| path | |
|---|---|
| `include/dsp/eq.h` | public API |
| `src/eq_mimo.c` | equalizer kernels (lane-parallel, templated per configuration), dispatch |
| `src/eq_a55.S`, `src/eq_a55.h` | generated Cortex-A55 kernels (do not edit) |
| `src/chest.c` | channel estimation helpers |
| `tools/gen_eq_a55.py`, `tools/eqsched.py` | kernel generator and A55 scheduler |
| `tools/mca_trace.py`, `tools/mca_table.py` | llvm-mca measurements |
| `test/test_eq.c`, `test/chain_eq.c` | accuracy, bit-exactness, receiver chain |
| `bench/bench_eq.c`, `bench/armral_vs_eq.c` | speed, ArmRAL comparison |
| `docs/api.md`, `docs/design.md` | integration guide, design notes |

Not done: DVB-S2 single-carrier equalizer, 8 layers, cs16/fixed-point
arithmetic (`docs/design.md` explains why the latter does not pay).
