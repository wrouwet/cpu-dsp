# libdsp_ofdm: OFDM resource grid, precoding and sequences

Part of [cpu-dsp](../README.md). The kernels around the FFT in a 5G NR
(TS 38.211) or LTE (TS 36.211) physical layer, specialised for Arm
Cortex-A55 (in-order, one 128-bit NEON op per cycle) and Cortex-A78
(out-of-order), with a portable scalar C path that builds and passes the
same tests everywhere.

| Module | What | Status |
|---|---|---|
| Gold sequence | c(n) at any c_init and offset (polynomial jump), words / packed / bits / masks / +-1, fused bit and LLR (de)scrambling, QPSK reference signals | **verified** (bit-exact vs spec reference, Sionna, ArmRAL) |
| Sequences | Zadoff-Chu (+ closed-form DFT, PRACH root tables), low-PAPR type 1 (6..24 tables, 30, ZC >= 36), LTE base sequences, NR/LTE PSS/SSS, DM-RS/PDCCH DM-RS/PBCH DM-RS/CSI-RS/CRS c_init and values | **verified** |
| Resource grid | PDSCH/PUSCH RE mapping and RX extraction around DM-RS (type 1/2, CDM groups, single/double symbol), PT-RS, reserved REs; DM-RS and PT-RS value streams | **verified** (per-RE reference, Sionna DM-RS grids) |
| Layers, precoding | layer mapping/demapping (symbols, LLRs), precoding 1-4 layers onto 1-16 ports per PRG, PUSCH codebook | **verified** (double-precision reference) |
| OFDM symbols | CP lengths (all numerologies, extended, LTE), CP insertion, 38.211 5.4 phase compensation, grid <-> FFT-bin map (k0, LTE DC) fused with a complex factor | **verified** |

API: [docs/api.md](docs/api.md) (also which cpu-dsp libraries use what).
Design notes: [docs/design.md](docs/design.md). ArmRAL comparison:
[docs/armral_comparison.md](docs/armral_comparison.md).

## Performance (llvm-mca)

There is no A55 or A78 hardware here yet, so the numbers are llvm-mca 21
models run on the qemu instruction trace of one call
(`ofdm/tools/mca_trace.py`; cycles include call overhead and setup,
caches and branch prediction are not modelled). LLVM 21's
`-mcpu=cortex-a78` uses a Cortex-A57-class model that issues one q-form
FMLA per cycle where the real A78 has two FMA pipes, so the Neoverse-N1
model (same generation, closer FP pipes) is given as a cross-check; expect
real A78 results between the two for FMA-bound kernels. The A55 column
runs the A55 kernels (generated assembly for the Gold loops), the A78/N1
columns the kernels the library picks on out-of-order cores.

Cycles per unit, 273 PRB (3276 subcarriers) where it applies:

| Kernel | Unit | A55 | A78 | N1 | ArmRAL 26.10 A55 / A78 / N1 |
|---|---|---|---|---|---|
| Gold sequence, words | bit | 0.133 | 0.055 | 0.054 | |
| Gold sequence, packed bytes | bit | 0.144 | 0.061 | 0.064 | 0.387 / 0.223 / 0.169 |
| bits (0/1 per byte) | bit | 0.356 | 0.245 | 0.176 | |
| bit scrambling (fused), bit-per-byte | bit | 0.425 | 0.290 | 0.210 | |
| bit scrambling (fused), packed | bit | 0.178 | 0.061 | 0.057 | |
| LLR descrambling (fused) | LLR | 0.406 | 0.282 | 0.210 | |
| QPSK reference signal cf32 / cs16 | bit | 1.16 / 0.65 | 0.74 / 0.43 | 0.56 / 0.34 | |
| Gold init, offset 0 / offset 100003 | call | 179 / 1754 | 88 / 1016 | | |
| precode cf32 2x2 | RE | 8.4 | 5.0 | 4.0 | 46.0 / 15.0 / - |
| precode cf32 4x4 | RE | 24.2 | 18.1 | 12.0 | 124.0 / 44.0 / - |
| precode cf32 4 layers -> 8 ports | RE | 48.3 | 36.1 | 24.0 | |
| precode cf32 1 layer -> 4 ports (codebook) | RE | 16.7 | 8.1 | 5.0 | |
| precode cs16 2x2 | RE | 5.4 | 2.8 | 2.6 | |
| precode cs16 4x4 | RE | 12.2 | 5.6 | 8.0 | 113.5 / 36.1 / - |
| layer mapping cf32, 4 / 2 layers | symbol | 2.38 / 2.63 | 1.38 / 1.50 | 0.75 / 0.75 | |
| RE mapping, DM-RS type 1 / type 2 | layer-RE | 2.21 / 3.48 | 1.22 / 1.58 | 0.73 / 0.94 | |
| RE extraction cf32, type 1 / type 2 | RE | 2.31 / 3.25 | 1.29 / 1.51 | 0.76 / 0.91 | |
| RE extraction cs16, type 1 | RE | 1.17 | 0.65 | | |
| grid -> FFT bins with phase (cf32, 4096 bins) | bin | 3.75 | 1.69 | 0.93 | |
| FFT bins -> grid with phase | bin | 2.86 | 1.52 | 0.82 | complex multiply: 7.3 / 2.5 / - per sample |
| CP insertion (cf32, 4096 + 288) | sample | 2.14 | 1.25 | 0.75 | |

The Gold loops on the A55 come from `tools/gen_gold_a55.py` (cpu-fec's
A55 list scheduler and annealer); the scheduler's model gives 50 cycles
per 512 bits for words (0.098/bit) and 189 for LLR descrambling
(0.37/LLR) in the loop, against 0.15 and 0.69 per bit for the compiled
loops; the table includes the call and the generator start.

End-to-end TX per slot, 273 PRB, 4 layers on 4 ports, 14 symbols, DM-RS
type 1 at symbols 2 and 11, cf32, without the IFFT (thousands of cycles):

| Step | A55 | A78 | N1 |
|---|---|---|---|
| layer mapping (157k symbols) | 374 | 217 | 118 |
| RE mapping, 4 layers | 406 | 225 | 135 |
| precoding 4x4 (14 x 3276 REs) | 1110 | 830 | 552 |
| grid -> FFT bins + phase, 4 ports x 14 | 859 | 388 | 214 |
| CP insertion, 4 ports x 14 | 524 | 308 | 185 |
| **total, separate passes** | **3270** | **1970** | **1200** |
| fused: the precoder writes the FFT bins (phase folded into W), IFFT writes at buf + CP, 288-sample CP copy | **~1950** | **~1310** | **~830** |

The fused form needs no new kernels: `dsp_ofdm_precode_cf32` takes any
output pointers, so per symbol it can write straight into the two halves
of each port's FFT input buffer (with W multiplied by that symbol's phase
factor, `dsp_ofdm_phase_comp`), and `dsp_ofdm_cp_insert_inplace_cf32`
copies only the CP. On a 1.8 GHz A55 the fused slot is about 1.1 ms of one
core per 0.5 ms slot (30 kHz SCS), i.e. 2-3 A55 cores or one A78 core for
4x4 at 100 MHz, before the IFFT.

## Verification

- Every sequence bit-exact against references written from the spec text
  (bit-serial LFSRs, literal formulas in double precision), plus 25 Sionna
  Gold vectors and ArmRAL's `armral_seq_generator` (200 seeds).
- Spec tables (low-PAPR phases, PRACH roots, PT-RS k_ref, LTE phases) are
  generated from the 3GPP .docx (`tools/gen_seq_tables.py`) and agree with
  an independent transcription; the PUSCH codebook comes from Sionna's
  transcription (`tools/gen_codebook.py`).
- Grid mapping: 400 random configurations RE by RE against a reference
  written from 38.211 7.3.1.5/7.4.1.1.2/7.4.1.2.2, mapping/extraction round
  trips, and 25 PUSCH DM-RS grids from Sionna (all ports, OCC signs).
- Precoding against double precision (random shapes, PRGs, all 71
  codebook matrices); cs16 bit-exact between NEON and scalar.
- Builds and tests: x86 (scalar), AArch64 NEON and AArch64 scalar under
  `qemu-aarch64`.

```
cmake -S ofdm -B build-ofdm && cmake --build build-ofdm && ctest --test-dir build-ofdm
cmake -S ofdm -B build-ofdm-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
```
