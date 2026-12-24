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

There is no A55 or A78 hardware here yet, so the numbers are llvm-mca's
`-mcpu=cortex-a55` and `-mcpu=cortex-a78` models run on the qemu
instruction trace of one call (`ofdm/tools/mca_trace.py`, cycles include
call overhead and setup; caches and branch prediction are not modelled).
LLVM's cortex-a78 model is an A57-class model that issues one q-form FMLA
per cycle where the real A78 has two, so FMA-bound kernels will be faster
on hardware than the A78 column says.

Cycles per unit, 273 PRB (3276 subcarriers) where it applies:

| Kernel | Unit | Cortex-A55 | Cortex-A78 | ArmRAL 26.10 A55 / A78 |
|---|---|---|---|---|
| Gold sequence, words / packed | bit | GOLDW | GOLDW78 | 0.387 / 0.223 |
| LLR descrambling (fused) | LLR | GOLDL | GOLDL78 | - |
| bit scrambling (fused), bit-per-byte | bit | GOLDS | GOLDS78 | - |
| Gold init (offset 0 / offset 100003) | call | 179 / 1754 | 88 / 1016 | - |
| precode cf32 2x2 | RE | 8.4 | 5.0 | 46.0 / 15.0 |
| precode cf32 4x4 | RE | 24.2 | 18.1 | 124.0 / 44.0 |
| precode cf32 4 layers -> 8 ports | RE | 48.3 | 36.1 | - |
| precode cf32 1 layer -> 4 ports (codebook) | RE | 16.7 | 8.1 | - |
| precode cs16 2x2 / 4x4 | RE | 5.4 / 12.2 | 2.8 / 5.6 | - / 113.5 / 36.1 (4x4) |
| layer mapping, 4 layers | symbol | 2.75 | 1.38 | - |
| RE mapping, DM-RS type 1 / type 2 | layer-RE | 2.21 / 3.48 | 1.22 / 1.58 | - |
| RE extraction, type 1 / type 2 (cf32) | RE | 2.31 / 3.25 | 1.29 / 1.51 | - |
| RE extraction, type 1 (cs16) | RE | 1.17 | 0.65 | - |
| grid -> FFT bins with phase (cf32, 4096 bins) | bin | 3.75 | 1.69 | complex multiply: 7.3 / 2.5 per sample |
| CP insertion (cf32, 4096 + 288) | sample | 2.14 | 1.25 | - |

End-to-end TX per slot, 273 PRB, 4 layers on 4 ports, 14 symbols, DM-RS
type 1 at symbols 2 and 11, cf32, without the IFFT:

| Step | A55 cycles | A78 cycles |
|---|---|---|
| layer mapping (157k symbols) | 433k | 216k |
| RE mapping, 4 layers | 406k | 225k |
| precoding 4x4 (14 x 3276 REs) | 1110k | 830k |
| grid -> FFT bins + phase, 4 ports x 14 | 859k | 388k |
| CP insertion, 4 ports x 14 | 524k | 308k |
| **total, separate passes** | **3.33M** | **1.97M** |
| fused: precoder writes the FFT bins (phase folded into W), IFFT writes at buf + CP, 288-sample CP copy | **2.0M** | **1.3M** |

The fused form needs no new kernels: `dsp_ofdm_precode_cf32` takes any
output pointers, so per symbol it can write straight into the two halves
of each port's FFT input buffer (with W multiplied by that symbol's
phase factor), and `dsp_ofdm_cp_insert_inplace_cf32` copies only the CP.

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
