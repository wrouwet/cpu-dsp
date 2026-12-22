# cpu-fec

Fast forward error correction on general-purpose CPUs. The goal is the
highest decoded throughput per core at near-reference SNR, on Arm (NEON,
Cortex-A55 first) and x86 (SSE4.1 today, AVX2/AVX-512 next).

| Standard | Code | Encode | Decode | Status |
|---|---|---|---|---|
| 5G NR (TS 38.212) | LDPC BG1/BG2, all 51 Z | yes | int8 layered offset min-sum | **working, verified** |
| 5G NR | CRC, segmentation, rate matching, HARQ combining | yes | yes | **working, verified** |
| 5G NR | Polar (PBCH, DCI, UCI incl. PC bits, segmentation) | yes | CA-SCL, int16 | **working, verified**; speed work open, [#3](https://github.com/wrouwet/cpu-fec/issues/3) |
| 5G NR | Small block codes (UCI 1-11 bits) | | | planned, [#7](https://github.com/wrouwet/cpu-fec/issues/7) |
| LTE (TS 36.212) | Turbo | | | planned, [#1](https://github.com/wrouwet/cpu-fec/issues/1) |
| DVB-S2 / DVB-S2X (EN 302 307) | LDPC + BCH | | | planned, [#2](https://github.com/wrouwet/cpu-fec/issues/2) |

Contributions from people and AI agents are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and the
[issues](https://github.com/wrouwet/cpu-fec/issues).

## Performance

5G NR LDPC decoder, **one x86 core**: Intel Core i7-7600U (Kaby Lake,
2.8 GHz base, up to 3.9 GHz turbo), SSE4.1 path, GCC, `-O3 -march=native`,
pinned with `taskset`. Throughput counts information bits K'. Command:
`taskset -c 2 ./build/bench_ldpc`.

| Code | 10 fixed iterations | Early termination (avg iterations) |
|---|---|---|
| BG1 Z=384, rate 1/3 (K'=8448) | 37.5 Mbps | 41.8 Mbps (7.7) |
| BG1 Z=384, rate 1/2 | 49.4 Mbps | 51.0 Mbps (9.0) |
| BG1 Z=384, rate 8/9 | 120.9 Mbps | 238.4 Mbps (3.9) |
| BG2 Z=384, rate 1/5 (K'=3840) | 30.0 Mbps | 29.1 Mbps (9.95) |
| BG2 Z=384, rate 2/3 | 100.6 Mbps | 155.3 Mbps (4.9) |
| BG2 Z=52, rate 1/3 (K'=500) | 28.2 Mbps | 48.0 Mbps (4.9) |

The early-termination runs use SNRs close to the waterfall, so the
average iteration count is high. At typical operating SNR it is lower and
throughput is higher.

### Against the state of the art (same machine, same core)

**OCUDU** (formerly srsRAN Project) `ldpc_decoder_benchmark`, its AVX2
decoder (32 lanes), against cpu-fec's SSE4.1 decoder (16 lanes). Same cases
as OCUDU's benchmark: Z=384, 6 fixed iterations, random ±10 LLRs, Mbps on
K = 22Z / 10Z. OCUDU reports the median; cpu-fec reports the mean.

| Case | cpu-fec SSE4.1 | OCUDU AVX2 | Ratio |
|---|---|---|---|
| BG1, R=0.917 (4 core rows) | 182.0 Mbps | 132.0 Mbps | 1.38× |
| BG1, R=1/3 (all 46 rows) | 55.1 Mbps | 29.3 Mbps | 1.88× |
| BG2, R=0.833 | 191.8 Mbps | 120.5 Mbps | 1.59× |
| BG2, R=1/5 | 43.6 Mbps | 20.3 Mbps | 2.15× |

**AFF3CT** v4.8.0: horizontal-layered offset min-sum on the NR BG1 Z=384
matrix (`conf/dec/LDPC/5G/NR_1_1_384.qc`), 6 iterations, AVX2 inter-frame
SIMD. Its 8-bit layered decoder refuses inter-frame mode, so this is
16-bit, 16 frames in parallel. Decoder-only throughput from `--sim-stats`:
**19.9 Mbps**, against **55.1 Mbps** for cpu-fec on the same graph (2.8×).

Both baselines were built from source here with `-march=native`. OCUDU
commit 04251f9; AFF3CT 4.8.0-3-g8980061. OpenAirInterface is still to do
([#6](https://github.com/wrouwet/cpu-fec/issues/6)). Cortex-A55 numbers come
once the code runs on hardware (qemu checks correctness only).

### Polar decoding

CA-SCL decode time per block on the same core (`bench/bench_polar`):

| Case | L=1 (SC) | L=8 |
|---|---|---|
| PBCH (K=56, E=864) | 59.7 µs | 178 µs |
| DCI A=40, E=216 | 30.9 µs | 127 µs |
| UCI A=100, E=300 | 42.9 µs | 208 µs |

The SNR is at reference level (below), but this decoder is a plain
bit-by-bit list decoder. Fast-SSC special nodes, a cached code
construction and SIMD f/g are the next step
([#3](https://github.com/wrouwet/cpu-fec/issues/3)).

## SNR performance

Es/N0 (QPSK, AWGN) needed for BLER = 10⁻², int8 decoder against
floating-point layered belief propagation (exact check-node update) on the
same frames. Both use at most 10 iterations; rv0; 400 frames per point,
interpolated on a 0.1 dB grid (`tools/snr_table.py`).

| Code | int8 OMS (dB) | float BP (dB) | gap (dB) |
|---|---|---|---|
| BG1 K'=8448 R=1/3 | -0.84 | -1.00 | 0.16 |
| BG1 K'=8448 R=1/2 | 1.47 | 1.25 | 0.22 |
| BG1 K'=8448 R=8/9 | 6.37 | 6.40 | -0.03 |
| BG2 K'=3840 R=1/5 | -3.20 | -3.54 | 0.34 |
| BG2 K'=1000 R=1/3 | -0.54 | -0.73 | 0.19 |
| BG2 K'=500 R=2/3 | 3.97 | 3.94 | 0.02 |

The int8 decoder is within 0.35 dB of float BP everywhere and within
0.25 dB except low-rate BG2. Settings: LLR scale 4 (1 LSB = 0.25), offset
2, check-node clamp 31.

**Polar**: CA-SCL (L=8) against Sionna's float SCL decoder (L=8), UCI
A=100, E=300, BPSK/AWGN, 4000 frames per point. The two agree within
statistical noise:

| Es/N0 (dB) | cpu-fec BLER | Sionna BLER |
|---|---|---|
| -4.0 | 0.296 | 0.286 |
| -3.5 | 0.109 | 0.113 |
| -3.0 | 0.0315 | 0.0305 |
| -2.5 | 0.0040 | 0.0065 |
| -2.0 | 0.00075 | 0.0010 |

## How the LDPC decoder is fast

- **16 checks per vector, int8.** Vectorised along the lifting size Z, with
  saturating 8-bit arithmetic.
- **One kernel per row degree.** A row's variable-to-check messages stay in
  registers between the min pass and the update pass. The kernel is written
  once against a small vector layer (`src/vec16.h`) and compiled for NEON
  and SSE4.1.
- **Cheap circulant rotations.** Each edge's window crosses the end of its
  column in at most one 16-check chunk per layer. That chunk takes a cold
  path (two loads and a blend, two stores). Every other chunk is one load
  and one store.
- **Less work per iteration.** Degree-1 parity columns are never updated;
  they stay as read-only channel LLRs. Rows whose parity was never
  transmitted are skipped, which at high code rate leaves only the 4 core
  rows.
- **Cheap, safe early termination.** A per-row parity check runs inside the
  layer pass. When it passes, one full syndrome pass confirms before the
  decoder stops.
- **Saturation control.** Check-node messages are clamped (31 at the
  recommended LLR scale), so saturated values can't collapse.

Every SIMD kernel has a scalar twin with identical integer arithmetic.
Tests require them to be bit-exact.

## Verification

- 3GPP tables are generated from the TS 38.212 .docx (`tools/gen_tables.py`).
- Encoder output satisfies H·c = 0 for all 102 (BG, Z), checked against the
  spec table directly.
- LDPC encoder and rate matching match NVIDIA Sionna bit-exactly
  (`test/vectors`, `tools/gen_ldpc_vectors.py`).
- Polar encoder chains match Sionna bit-exactly on 34 cases: the UCI chain,
  and the DCI structure with a plain CRC24C (`tools/gen_polar_vectors.py`).
  DCI with the all-ones CRC init and RNTI masking, PC bits and segmentation
  follow the spec text and are covered by round-trip tests (`test_polar`).
- SIMD == scalar on random noisy frames, including partially received
  buffers.
- BLER is compared with floating-point layered belief propagation on the
  same frames (`test/bler_ldpc`).

## Build

```
cmake -B build && cmake --build build && ctest --test-dir build        # x86 (-march=native)
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
cmake --build build-a64 && ctest --test-dir build-a64                  # AArch64 NEON, tests via qemu
taskset -c 2 ./build/bench_ldpc                                        # throughput, one core
./build/bler_ldpc 1 8448 25344 -1.4 -0.4 0.2 1000                       # BLER vs float BP
```

LLR convention: int8, positive means bit 0, recommended scale 4 (1 LSB =
0.25), offset 2.

## License

Apache-2.0
