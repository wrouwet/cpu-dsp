# cpu-dsp

Fast signal-processing libraries for general-purpose CPUs: Arm (NEON,
Cortex-A55 first; SVE with 256/512-bit vectors) and x86 (SSE4.1, AVX2,
AVX-512BW). Each library is a plain C API with run-time kernel selection
and bit-identical results on every target.

| Library | Directory, CMake target | Scope | Status |
|---|---|---|---|
| **cpu-fec** (this page) | `/`, `cpufec::nr5g` | channel coding: 5G NR LDPC/polar/small codes, LTE turbo, DVB-S2/S2X LDPC+BCH, CRC, rate matching, HARQ | working, verified |
| **fft** | [`fft/`](fft/README.md), `cpudsp::fft` | complex FFT 12..8192 (all 2^a 3^b 5^c sizes incl. DFT-s-OFDM), real FFT 32..8192, cf32 and Q15 | working, verified |
| **filter** | [`filter/`](filter/README.md), `cpudsp::filter` | FIR, polyphase resampling for 5G/LTE rates, DVB-S2 RRC, DC/IQ/AGC, sample formats, O-RAN BFP and mu-law compression | working, verified |
| **sync** | [`sync/`](sync/README.md), `cpudsp::sync` | NR/LTE cell search (PSS/SSS/PBCH DMRS), CFO/NCO, PRACH detection, DVB-S2 frame/timing/carrier sync, measurements | working, verified |
| **ofdm** | [`ofdm/`](ofdm/README.md), `cpudsp::ofdm` | Gold/ZC/low-PAPR/PSS/SSS/DMRS/PTRS/CRS sequences, scrambling, CP and phase compensation, RE mapping/extraction, layer mapping, precoding | working, verified |
| **eq** | [`eq/`](eq/README.md), `cpudsp::eq` | DM-RS LS channel estimation, interpolation, noise estimation; ZF/MMSE/IRC MIMO equalization 1-8 rx x 1-4 layers with per-RE SINR for the demapper | working, verified |
| **modem** | [`modem/`](modem/README.md), `cpudsp::modem` | mapping and exact max-log soft demapping: NR/LTE pi/2-BPSK..1024QAM, all 49 DVB-S2/S2X constellations; int8 LLRs at cpu-fec's scale, fused descrambling | working, verified |
| sort, ArmRAL-compatible API | in progress | sorting/searching, an armral.h drop-in | in progress |

The DSP libraries (everything except cpu-fec's x86 paths) target Arm:
Cortex-A55 and Cortex-A78 are the main cores, with kernels picked per call
or per plan so mixed A55+A78 systems are handled; a portable scalar build
runs everywhere and gives the same results. Each library builds on its
own or together from the root (`cmake -B build && cmake --build build`),
exports only its own prefix (`dsp_fft_`, `dsp_filt_`/`dsp_fh_`,
`dsp_sync_`, `dsp_ofdm_`/`dsp_seq_`), and installs a CMake package and
a pkg-config file.

### DSP libraries against ArmRAL 26.10 (Cortex-A55 model, not yet measured)

Cycles from llvm-mca on the instruction stream of one call (qemu trace),
ArmRAL 26.10 built for NEON with `-mcpu=cortex-a55`. Model numbers: the
LDPC measurements in #9 show llvm-mca's A55 model is optimistic for code
scheduled against it, so these ratios may move either way on silicon;
measurements are being collected in #11. Full tables, A78-class numbers and accuracy are in
each library's docs.

| Kernel | cpu-dsp | ArmRAL | Faster by |
|---|---|---|---|
| FFT cf32 1024 | 11.2k cycles | 36.9k | 3.3x |
| FFT cs16 (Q15) 1024 | 7.8k | 44.0k | 5.6x |
| FFT cf32 4096 | 50.8k | 167k | 3.3x |
| DFT-s-OFDM cf32 1200 | 15.7k | 48.3k | 3.1x |
| Real FFT f32 4096 | 36.7k | 81.3k | 2.2x |
| FIR cf32 complex taps, 32 taps (per output per tap) | 1.37 | 3.26 | 2.4x |
| Half-band decimation by 2 (per output; 47 vs 48 taps) | 25.2 | 143.7 | 5.7x |
| O-RAN BFP 9-bit compress / decompress (per PRB) | 41 / 28 | 60 / 45 | 1.5x / 1.6x |
| O-RAN mu-law 9-bit compress / decompress (per PRB) | 77 / 78 | 117 / 101 | 1.5x / 1.3x |
| Gold sequence (per bit) | 0.144 | 0.387 | 2.7x |
| Precoding cf32 4x4 (per RE) | 24.2 | 124 | 5.1x |
| Precoding cs16 4x4 (per RE) | 12.2 | 114 | 9.3x |
| PSS correlation, 2048 lags x 3 (vs ArmRAL vecdot i16 32-bit) | 330k | 3.12M | 9.5x |
| MIMO equalization 1x2 MRC (per RE; ArmRAL: solve only) | 8.1 | 13.9 | 1.7x |
| MIMO 2x2 MMSE per RE (ArmRAL: inverse + solve) | 29.9 | 41.0 | 1.4x |
| MIMO 4x4 MMSE per RE (ArmRAL: inverse + solve, no Gram matrix) | 203 | 136 | **0.67x** |
| MIMO 4x4 MMSE, one channel per 4 REs | 150 | 61.9 | **0.41x** |
| QPSK soft demap cs16 to int8 (per symbol) | 2.86 | 3.18 | 1.1x |
| 16QAM / 64QAM / 256QAM soft demap (per symbol) | 5.08 / 8.68 / 13.3 | 4.58 / 5.96 / 7.87 | **0.90x / 0.69x / 0.59x** |
| 16QAM / 64QAM / 256QAM mapping (per symbol) | 3.57 / 4.50 / 4.23 | 5.90 / 6.92 / 5.42 | 1.7x / 1.5x / 1.3x |

The FFT comparison was re-measured independently of the agent that
wrote it (same tools, results within 0.1%); all libraries' tests were
re-run independently on x86, AArch64 and the scalar build. Bit-exact
where the output is defined by a standard: the O-RAN compression output
is byte-identical to ArmRAL's, the Gold sequence matches ArmRAL and
Sionna.

Other headline numbers (A55 model, 1.8-2 GHz class core): a 20 ms PSS
search at 1.92 Msps takes about 15% of one core; NR SSS detection 69k
cycles (336 hypotheses); PRACH detection (L = 839, 64 preambles) 112k
cycles per antenna; a 273-PRB, 4-layer TX slot (mapping, precoding,
CP; no IFFT) about 3.3M cycles.

Open item: at 4 layers, and when one channel matrix serves several REs,
ArmRAL's matrix inverse plus solve is faster than the eq library's
complete per-RE kernel (ArmRAL's figure excludes the Gram matrix and
G = A^-1 H^H, so a complete ArmRAL receiver costs more than shown). The
eq library's 4x4 Gram phase is still compiled C; generating it is the next
step. eq is more accurate on correlated channels (4x4 at 30 dB: -76 / -56
dB mean / worst RE error against ArmRAL's -60 / -30 dB).

Second open item: ArmRAL's 16-256QAM soft demapper is faster (up to 1.7x
on the A55 model, about 2x on A78-class models) because it uses a
threshold approximation; the modem library computes exact max-log. At the
same LLR scale ArmRAL's LLRs are off by 4-10 LSB on average (up to 55)
against 0.02 (up to 1) for the modem library. With the min-sum LDPC
decoder both give the same BLER at 16/64/256QAM (1000 frames per point,
same frames); the modem kernels are not yet A55-scheduled assembly.

## cpu-fec: forward error correction

The goal is the highest decoded throughput per core at near-reference
SNR.

| Standard | Code | Encode | Decode | Status |
|---|---|---|---|---|
| 5G NR (TS 38.212) | LDPC BG1/BG2, all 51 Z | yes | int8 layered offset min-sum | **working, verified** |
| 5G NR / LTE | CRC, segmentation, rate matching, HARQ soft combining (IR and chase, limited buffer) | yes | yes | **working, verified** |
| 5G NR | Polar (PBCH, DCI, UCI incl. PC bits, segmentation) | yes | fast-SSCL (CA-SCL), int16 | **working, verified** |
| 5G NR | Small block codes (UCI 1-11 bits) | yes | ML | **working** |
| LTE (TS 36.212) | Turbo: segmentation, QPP, rate matching | yes | windowed max-log-MAP, int16 or int8 | **working, verified** |
| DVB-S2 / DVB-S2X (EN 302 307-1/-2) | LDPC (all 55 codes) + BCH, bit interleaver, VL-SNR shortening/puncturing | yes | int8 layered OMS + BCH (BM/Chien) | **working, verified** |

**Using it in a stack:** a plain C API (`nr5g/nr5g.h`, `lte/lte.h`,
`dvb/dvb.h`); SIMD and assembly kernels are picked at run time and give
identical results everywhere. Installs as a CMake package (`cpufec::nr5g`)
and pkg-config module. See the [integration guide](docs/api.md) and
[examples/nr_chains.c](examples/nr_chains.c).

Contributions from people and AI agents are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and the
[issues](https://github.com/wrouwet/cpu-dsp/issues).

## Performance

5G NR LDPC decoder, **one x86 core**: Intel Core i7-7600U (Kaby Lake,
2.8 GHz base, up to 3.9 GHz turbo), AVX2 path (32 lanes, chosen at run time;
SSE4.1 16-lane path otherwise), GCC 15, `-O3 -march=native` (`-DCPUFEC_NATIVE=ON`), pinned with
`taskset`. Throughput counts information bits K'. Command:
`taskset -c 3 ./build/bench_ldpc`, median of three runs, idle machine on AC
power.

| Code (modulation assumed for the bandwidth) | 10 fixed iterations: info / LLRs/s / 5G MHz | Early termination: info (avg it) / LLRs/s / 5G MHz |
|---|---|---|
| BG1 Z=384, rate 1/3 (K'=8448), QPSK | 79.5 Mbps / 239 M / 159 MHz | 97.9 Mbps (7.4) / 294 M / 196 MHz |
| BG1 Z=384, rate 1/2, 16QAM | 118.5 Mbps / 237 M / 79 MHz | 126.4 Mbps (8.8) / 253 M / 84 MHz |
| BG1 Z=384, rate 8/9, 256QAM | 312.2 Mbps / 351 M / 59 MHz | 729.0 Mbps (3.4) / 820 M / 137 MHz |
| BG2 Z=384, rate 1/5 (K'=3840), QPSK | 58.9 Mbps / 295 M / 196 MHz | 58.2 Mbps (9.9) / 291 M / 194 MHz |
| BG2 Z=384, rate 2/3, 64QAM | 231.6 Mbps / 347 M / 77 MHz | 427.2 Mbps (4.5) / 641 M / 142 MHz |
| BG2 Z=52, rate 1/3 (K'=500), QPSK | 48.2 Mbps / 145 M / 96 MHz | 89.9 Mbps (4.5) / 270 M / 180 MHz |

Mbps counts information bits; LLRs/s counts received coded bits (Mbps x
E/K'). "5G MHz" is the NR carrier bandwidth one core can decode for **one
layer** at that modulation, with about 0.75 M data resource elements per
second per MHz after DMRS and control overhead (LLRs/s / (0.75 M x Qm)). For a given carrier the decoder's input rate is fixed by the
resource elements and the modulation (coded bits/s = RE/s x Qm x layers),
not by the code rate, so LLRs/s is the figure to compare against a
carrier. Per LLR, low code rates cost only about 1.4x more than high ones.

The early-termination runs use SNRs close to the waterfall, so the
average iteration count is high. At typical operating SNR it is lower and
throughput is higher.

### LDPC core budget per carrier

Fraction of one core for LDPC decoding, **one layer**. x86: measured
above. Cortex-A55: measured on an NXP i.MX 95 (FRDM-IMX95-PRO, 1.8 GHz,
one pinned core, by @mxstrk, #9/#10; "typical" scales the measured
10-iteration time by the iteration counts). Cortex-A78 (2.4 GHz): llvm-mca
on the instruction stream of a full decode (see "Cortex-A55 (model)"). Data
resource elements after DMRS/control overhead: about 14 M/s for a 20 MHz
NR carrier (106 PRB at 15 kHz, or 51 PRB at 30 kHz) and 78 M/s for
100 MHz (273 PRB at 30 kHz). "Worst case" is every block at 10
iterations; "typical" uses the early-termination iteration counts at a
10% BLER operating point (3.4 at rate 8/9, 7.4 at 1/3).

| Carrier, MCS | Info rate | LLRs/s | x86: worst / typical | A55 (measured): worst / typical | A78 (model): worst / typical |
|---|---|---|---|---|---|
| 20 MHz, QPSK R=0.3 (cell edge) | 8.4 Mbps | 28 M | 0.12 / 0.10 | 1.2 / 0.89 | 0.38 / 0.28 |
| 20 MHz, 64QAM R=0.93 (MCS 28) | 78 Mbps | 84 M | 0.24 / 0.10 | 2.4 / 0.82 | 0.87 / 0.29 |
| 20 MHz, 256QAM R=0.93 | 104 Mbps | 112 M | 0.32 / 0.14 | 3.3 / 1.1 | 1.2 / 0.39 |
| 100 MHz, QPSK R=0.3 | 47 Mbps | 156 M | 0.65 / 0.53 | 6.7 / 4.9 | 2.1 / 1.6 |
| 100 MHz, 64QAM R=0.93 | 435 Mbps | 468 M | 1.3 / 0.57 | 14 / 4.6 | 4.9 / 1.6 |
| 100 MHz, 256QAM R=0.93 | 580 Mbps | 624 M | 1.8 / 0.76 | 18 / 6.1 | 6.5 / 2.2 |

Multiply by the number of layers; for TDD multiply by the share of slots
in that direction. The MCS tables never use high-order
modulation at low code rates (TS 38.214 Table 5.1.3.1-1/-2: 64QAM from
R = 0.43, 256QAM from 0.67), so the heavy cases are the high-MCS rows.
The A78 figures are model estimates: caches and branch prediction are
not modelled, and LLVM 21 has no Cortex-A78 model (it schedules -mcpu=cortex-a78 with the Cortex-A57 model; the
Neoverse-N1 model, a close A78 relative, gives about 15% fewer cycles).

LDPC encoder, same core (information bits K per second): BG1 Z=384 4.3 µs
per code block one bit per byte (1973 Mbps) and 1.84 µs packed (4584
Mbps); BG2 Z=384 3.0 µs / 1.18 µs; BG1 Z=15 0.55 µs / 0.46 µs.

### Against the state of the art (same machine, same core)

**OCUDU** (formerly srsRAN Project) `ldpc_decoder_benchmark`, its AVX2
decoder, against cpu-fec. Same cases as OCUDU's benchmark: Z=384, 6 fixed
iterations, random ±10 LLRs, Mbps on K = 22Z / 10Z. OCUDU reports the
median; cpu-fec reports the mean. cpu-fec columns were run back to back
(`CPUFEC_LANES=16` forces the SSE4.1 path).

| Case | cpu-fec AVX2 | cpu-fec SSE4.1 | OCUDU AVX2 | cpu-fec AVX2 / OCUDU |
|---|---|---|---|---|
| BG1, R=0.917 (4 core rows) | 537.1 Mbps | 315.0 Mbps | 132.0 Mbps | 4.1× |
| BG1, R=1/3 (all 46 rows) | 133.8 Mbps | 82.4 Mbps | 29.3 Mbps | 4.6× |
| BG2, R=0.833 | 557.0 Mbps | 327.8 Mbps | 120.5 Mbps | 4.6× |
| BG2, R=1/5 | 100.8 Mbps | 61.7 Mbps | 20.3 Mbps | 5.0× |

**AFF3CT** v4.8.0: horizontal-layered offset min-sum on the NR BG1 Z=384
matrix (`conf/dec/LDPC/5G/NR_1_1_384.qc`), 6 iterations, AVX2 inter-frame
SIMD. Its 8-bit layered decoder refuses inter-frame mode, so this is
16-bit, 16 frames in parallel. Decoder-only throughput from `--sim-stats`:
**19.9 Mbps**, against **133.8 Mbps** for cpu-fec AVX2 on the same graph
(6.7×; 82 Mbps with SSE4.1).

**OpenAirInterface** `nrLDPC_decoder` (AVX2, two-pass flooding min-sum),
same code blocks and noise ([details](docs/oai_comparison.md)). At 10
fixed iterations cpu-fec is 3.1-3.2x faster (BG1 R=1/3: 80.8 vs 25.6
Mbps). OAI also needs about 1 dB more Es/N0 at low rates, so at an
operating point where both decode every frame (OAI up to 25 iterations,
cpu-fec up to 10, both stopping early) cpu-fec is 4.3-7.0x faster per
code block.

**Arm RAN Acceleration Library** (ArmRAL 26.10, NEON) on a native Arm
core (Neoverse N2 CI runner), same frames
([details](docs/armral_comparison.md)): cpu-fec is 2.2-2.6x faster for
LDPC at fixed iterations (2.9-7x with early termination), 3.2-3.3x for
turbo, 1.5x for polar CA-SCL L=8 (3.7x at L=1), and equal on CRC. ArmRAL
also needs 0.2-0.4 dB more Es/N0 for LDPC and 0.2-0.3 dB for turbo at the
same LLR scale.

All baselines were built from source here with `-march=native`. OCUDU
commit 04251f9; AFF3CT 4.8.0-3-g8980061; OAI c5d3ed2. Cortex-A55 numbers
come once the code runs on hardware (qemu checks correctness only).

**AFF3CT on DVB-S2** (the five matrices it ships), same settings, 10 fixed
iterations, decoder-only throughput on the same core:

| DVB-S2 normal frame | cpu-fec AVX2 | AFF3CT AVX2 (16-bit inter-frame) | Ratio |
|---|---|---|---|
| rate 1/2 | 131.1 Mbps | 31.1 Mbps | 4.2× |
| rate 3/4 | 164.6 Mbps | 48.6 Mbps | 3.4× |
| rate 9/10 | 178.5 Mbps | 62.0 Mbps | 2.9× |

### LTE turbo decoding

Max-log-MAP over parallel windows, 6 full iterations, `bench/bench_turbo`.
The QPP interleaver maps every lane of an interleaved step to one
de-interleaved row (only the window changes), so interleaving is one byte
shuffle per row (NEON `tbl`, SSE `pshufb`, AVX2 two `pshufb` + blend).

| K = 6144 | int16 metrics | int8 metrics (opt-in) |
|---|---|---|
| AVX2 (16 / 32 windows) | 54.6 Mbps | 72.7 Mbps |
| SSE4.1 (8 / 16 windows) | 37.2 Mbps | 47.7 Mbps |

AFF3CT's turbo decoder (LTE interleaver, FAST implementation, AVX2
inter-frame, 6 iterations, scaling 0.75) on K = 6144: 26.7 Mbps with 8-bit
and 14.9 Mbps with 16-bit arithmetic. int8 costs about 0.15-0.2 dB against
int16 (normalized to the largest state every step).

### DVB-S2 / S2X LDPC decoding

10 fixed iterations, information bits K per second, `bench/bench_dvb`:

| Code | AVX2 |
|---|---|
| S2 1/2, normal | 131.1 Mbps |
| S2 3/4, normal | 164.6 Mbps |
| S2 9/10, normal | 178.5 Mbps |
| S2 1/2, short | 124.1 Mbps |
| S2X 13/45, normal | 76.3 Mbps |
| S2X 154/180, normal | 171.4 Mbps |

Encoding side (`bench/bench_dvb_enc`, S2 1/2 normal frame): BCH encode
10.5 µs, LDPC encode 7.8 µs, bit interleaving 3.9 µs per frame.

### Polar decoding

Fast-SSCL (rate-0, repetition, rate-1, single parity check nodes), cached
code construction, SIMD f/g; time per block including CRC check
(`bench/bench_polar`). OCUDU's SC decoder (rate dematching + decoding)
timed on the same core with a local harness:

| Case | cpu-fec SC | OCUDU SC | cpu-fec CA-SCL L=8 |
|---|---|---|---|
| PBCH (K=56, E=864) | 1.11 µs | 12.5 µs | 8.6 µs |
| DCI A=40, E=216 | 0.85 µs | 8.0 µs | 7.8 µs |
| UCI A=20, E=100 | 0.63 µs | 4.7 µs | 4.0 µs |
| UCI A=100, E=300 | 1.57 µs | 14.7 µs | 12.5 µs |

### Cortex-A78 (model)

Out-of-order cores (Cortex-A7x/X, Neoverse) run their own LDPC row
kernels, chosen per call from the core the thread runs on (big.LITTLE
aware, `nr5g_set_core()` to pin the choice; docs/api.md). llvm-mca
`-mcpu=cortex-a78` (LLVM 21 uses its Cortex-A57 model for it; Neoverse N1
as a cross-check): one BG1 Z=384 R=1/3 iteration about 83k cycles against
153k on the A55 model, rows 2-13% faster than with the A55 kernels; turbo
int16 K=6144 110k cycles per iteration. Details and the per-kernel
numbers in docs/design.md.

### Cortex-A55 (model)

Until the hardware arrives, llvm-mca's Cortex-A55 model gives per-step costs
for the NEON kernels (see docs/design.md). LDPC, generated assembly
(tools/gen_ldpc_a55.py), cycles per 16 checks: 63 for a degree-4 row plus
its degree-1 edge, 120 for degree 8 + 1, 265 for degree 19 (about 14 cycles
per edge). Turbo (generated assembly, tools/gen_turbo_a55.py): about 12
cycles per bit and half-iteration with int16 (8 windows) and about 8 with
int8 (16 windows), plus about 2 for the interleaver row shuffle.

CRC, bit packing and the (32, K) small-block decoder, same model: CRC24
over bit-per-byte input 0.15 cycles/bit with PMULL (a 8448-bit code block
in about 1.3k cycles), packed input 0.42 cycles/byte; pack 0.13 and unpack
0.22 cycles/bit; (32, 11) ML decoding about 1.5k cycles (fast Hadamard
transforms, decisions identical to exhaustive search). Details in
docs/design.md.

Polar (CA-SCL, from the qemu instruction trace of one decode fed to
llvm-mca, a lower bound): DCI A=40 E=216 about 9k cycles at L=1 and 82k at L=8, PBCH 13k and 98k
(3.4-5.7x fewer than before the rework; encoding 3-6x fewer; tables in
docs/design.md).

LDPC throughput per core, measured on a Cortex-A55 and estimated with
llvm-mca on the instruction stream of one full decode (qemu trace; A55 at
1.8 GHz, A78 at 2.4 GHz), with the 5G bandwidth one core covers for one
layer at the modulation shown:

| Code | Core | Cycles / iteration | 10 fixed iterations: info / LLRs/s / 5G MHz | Early termination: info / 5G MHz |
|---|---|---|---|---|
| BG1 Z=384 R=1/3, QPSK | A55, measured | 195k | 7.8 Mbps / 23 M / 16 MHz | ~10.5 Mbps / ~21 MHz |
| | A55, llvm-mca | 153k | 9.9 Mbps / 30 M / 20 MHz | 13.4 Mbps / 27 MHz |
| | A78, llvm-mca | 83k | 24.3 Mbps / 73 M / 49 MHz | 32.8 Mbps / 66 MHz |
| BG1 Z=384 R=1/2, 16QAM | A55, measured | 131k | 11.7 Mbps / 23 M / 7.8 MHz | |
| BG1 Z=384 R=8/9, 256QAM | A55, measured | 50k | 30.6 Mbps / 34 M / 5.7 MHz | ~91 Mbps / ~17 MHz |
| | A55, llvm-mca | 44k | 34.8 Mbps / 39 M / 6.5 MHz | 104 Mbps / 19 MHz |
| | A78, llvm-mca | 24k | 85.4 Mbps / 96 M / 16 MHz | 254 Mbps / 48 MHz |
| BG2 Z=384 R=1/5, QPSK | A55, measured | 118k | 5.9 Mbps / 29 M / 20 MHz | |
| | A55, llvm-mca | 98k | 7.0 Mbps / 35 M / 23 MHz | 7.1 Mbps / 23 MHz |
| | A78, llvm-mca | 53k | 17.4 Mbps / 87 M / 58 MHz | 17.5 Mbps / 58 MHz |
| BG2 Z=384 R=2/3, 64QAM | A55, measured | 31k | 22.5 Mbps / 34 M / 7.5 MHz | |
| BG2 Z=52 R=1/3, QPSK | A55, measured (before #10) | 16k | 5.6 Mbps / 17 M / 11 MHz | |
| | A78, llvm-mca | 7.0k | 17.3 Mbps / 52 M / 35 MHz | 38 Mbps / 76 MHz |

A55 "measured": NXP i.MX 95, Cortex-A55 r2p0 at 1.8 GHz, one pinned core,
10 fixed iterations, `bench_ldpc` after the hardware-scheduled kernels of
#10 (@mxstrk; #9 has the method and the issue rules). llvm-mca's A55
model was 12-28% optimistic for LDPC: it assumes in-order write-back
stalls the hardware does not have and treats `ldr q`/`str q` next to
ASIMD work as free, which they are not. All six cores together reach 96%
of six times one core. Everything else in this README marked A55 is still
an llvm-mca estimate; the joint measurement campaign is #11.

Expect real numbers below these, mostly at low rates: there the check-node
messages (about 120 KB for BG1 R=1/3) do not fit the A55's L1 data cache
and stream from L2/L3, which the model ignores. The model also assumes
in-order write-back behaviour that the scheduling relies on and that is
not yet confirmed on silicon. Code blocks are independent, so throughput
scales with cores until shared-cache bandwidth limits it. Turbo, 6 iterations:
roughly 10 Mbps with int16 metrics, 15 Mbps with int8. Measurements will replace these estimates.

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

**LTE turbo**: windowed int16 max-log-MAP with extrinsic scaling 0.75,
K = 1024, rate 1/3, 6 iterations, BPSK/AWGN, against Sionna's float
decoders on the same code:

| Es/N0 (dB) | cpu-fec | Sionna max-log | Sionna log-MAP |
|---|---|---|---|
| -4.2 | 0.318 | 0.531 | 0.076 |
| -4.0 | 0.094 | 0.218 | 0.018 |
| -3.8 | 0.012 | 0.061 | 0.002 |
| -3.6 | 0.0015 | 0.0055 | 0 |

About 0.15 dB better than plain max-log and 0.2 dB from exact log-MAP.

**DVB-S2**: full chain (BCH + LDPC), QPSK, 30 iterations, 200 frames per
point, against the ideal quasi-error-free Es/N0 of EN 302 307-1 Table 13
(computed with 50 iterations):

| QPSK code (normal) | Table 13 QEF | cpu-fec: 0/200 frame errors at |
|---|---|---|
| 1/2 | 1.00 dB | 1.00 dB |
| 3/4 | 4.03 dB | 4.10 dB (FER 0.005 at 4.00) |
| 9/10 | 6.42 dB | 6.40 dB |

## How the LDPC decoder is fast

- **16 to 64 checks per vector, int8.** Vectorised along the lifting size Z,
  with saturating 8-bit arithmetic: 16 lanes on NEON and SSE4.1, 32 on AVX2
  and 256-bit SVE, 64 on AVX-512BW and 512-bit SVE, chosen at run time.
  The SVE kernels are tested under qemu at every vector length; the 64-lane
  logic they share with AVX-512 is covered by the 512-bit SVE run. Neither
  has been timed on hardware yet.
  Z < 16 uses one vector per column with the rotation as a byte shuffle.
- **One kernel per row degree.** A row's variable-to-check messages stay in
  registers between the min pass and the update pass. The kernel is written
  once (`src/ldpc_kernel.inc`) against a small vector layer
  (`src/vec16.h`, `src/vec32.h`) and instantiated for each width.
- **Cheap circulant rotations.** Each edge's window crosses the end of its
  column in at most one 16-check chunk per layer. That chunk takes a cold
  path (two loads and a blend, two stores). Every other chunk is one load
  and one store.
- **Less work per iteration.** Degree-1 parity columns are never updated;
  they stay as read-only channel LLRs. Rows whose parity was never
  transmitted are skipped, which at high code rate leaves only the 4 core
  rows.
- **Cheap, safe early termination.** A full syndrome pass after each
  iteration, stopping at the first failing chunk; the kernels spend nothing
  on it.
- **Saturation control.** Check-node messages are clamped (31 at the
  recommended LLR scale), so saturated values can't collapse.

Every SIMD kernel has a scalar twin with identical integer arithmetic.
Tests require them to be bit-exact.

## Verification

- 3GPP tables are generated from the TS 38.212 and TS 36.212 .docx files
  (`tools/gen_tables.py`, `tools/gen_lte_tables.py`); equation text is
  recovered from the embedded WMF images (`tools/docx_text.py`).
- DVB-S2/S2X tables are generated from the ETSI PDFs
  (`tools/gen_dvb_tables.py`): every table must split into exactly K/360
  rows, addresses below N-K, BCH Kbch = Nbch - m t. The five DVB-S2
  matrices AFF3CT ships are reproduced edge for edge
  (`tools/check_dvb_vs_alist.py`).
- LTE turbo encoder matches Sionna bit-exactly including the tail bits
  (12 block sizes); turbo SIMD kernels are bit-exact with the scalar
  reference.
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
cmake -B build && cmake --build build && cmake --install build --prefix /opt/cpufec   # library + CMake package
cmake -B build && cmake --build build && ctest --test-dir build        # x86, portable (SSE4.2 + run-time AVX2/AVX-512)
cmake -B build-native -DCPUFEC_NATIVE=ON                               # x86 tuned for this machine (benchmarks)
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
cmake --build build-a64 && ctest --test-dir build-a64                  # AArch64 NEON, tests via qemu
taskset -c 2 ./build/bench_ldpc                                        # throughput, one core
./build/bler_ldpc 1 8448 25344 -1.4 -0.4 0.2 1000                       # BLER vs float BP
```

LLR convention: int8, positive means bit 0, recommended scale 4 (1 LSB =
0.25), offset 2.

## License

Apache-2.0
